# Magnetar CLI Guide

`magnetar` turns raw or partially processed DNA and RNA sequencing data into quality-checked inputs and vaccine rankings for [`vaxrank`](https://github.com/openvax/vaxrank), [`isovar`](https://github.com/openvax/isovar), and [`topiary`](https://github.com/openvax/topiary). Every remote backend runs through [`runplz`](https://github.com/pirl-unc/runplz) (`>=5.30.0`).

## Which Command Should I Use?

If you are exploring `magnetar` for the first time, pick the row matching your setup:

| Goal | Command | Spends cloud compute? |
|---|---|---|
| Check your local setup & backend prerequisites | `magnetar doctor` | No |
| Turn vendor PDFs, directories, or cloud buckets into a manifest | `magnetar intake ... --manifest-out patient.yaml` | No |
| Verify URIs, file integrity, BAM/CRAM headers, and genome build | `magnetar preflight --manifest patient.yaml` | No |
| Preview stages and commands for a patient | `magnetar run --manifest patient.yaml --dry-run -o ./plan` | No |
| Run a single patient locally or on one worker | `magnetar run --manifest patient.yaml --gpu -o ./out` | Only on remote `--backend` |
| Compile a multi-modality DAG for Slurm HPC, GCP, or Modal | `magnetar workflow build --manifest patient.yaml --profile site.yaml -o ./wf` | Only with `--submit` |
| Run a high-throughput sharded multi-wave PacBio/WGS/RNA patient on GCP | `magnetar cloud launch --manifest patient.yaml ...` | Yes |
| Reconcile VCFs, run holistic QC (`sleuth`), and run Vaxrank on finished NGS outputs | `magnetar finalize ./out --manifest patient.yaml --run-vaxrank` | No |

> **Tip:** If you already have called somatic VCFs, RNA alignments, and HLA alleles and just want vaccine ranking, the lightweight [`openvax`](https://github.com/openvax/openvax) front door routes directly to `vaxrank` and automatically delegates to `magnetar` only when heavy NGS prep is needed.

---

## Your First 5 Minutes (Zero Compute Spend)

```bash
# 1. Check installed binaries and optional Python companions
magnetar doctor

# 2. List available presets and curated bioinformatics tools
magnetar presets
magnetar tools

# 3. Preview a paired PacBio HiFi WGS + Kinnex RNA plan without running tools
magnetar run --manifest examples/pacbio_wgs_kinnex.yaml --gpu --dry-run -o ./pacbio_plan

# 4. Compile a portable WorkflowSpec and inspect every resolved image & command
magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --gpu -o ./pacbio_wf
magnetar tools --workflow ./pacbio_wf/workflow_spec.json
```

---

## Execution Entrypoints

### 1. `magnetar run` — Single-Command Preset Runner

Best for local runs, quick dry-run plans, vendor-PDF intake (`--intake`), or single-worker `runplz` execution.

```bash
# Recommended: manifest-driven run
magnetar run --manifest patient.yaml --gpu --run-vaxrank -o ./out

# Reuse pre-computed outputs from an earlier directory (skips redundant stages)
magnetar run --manifest patient.yaml --existing-dir ./prior_run --run-vaxrank -o ./out

# Pick one biopsy/timepoint from a longitudinal multi-site manifest
magnetar run --manifest examples/multisite_multimodal.yaml --timepoint baseline --dry-run -o ./baseline
```

`magnetar run` also accepts direct single-file flags (`--tumor-dna-fastq-1`, `--tumor-dna-bam`, `--rna-bam`, `--existing-vcf`, etc.) as convenience overrides and for programmatic `openvax` routing. For multi-assay cohorts or cloud pipelines, prefer a [PatientManifest YAML](manifests.md) (`--manifest`).

### 2. `magnetar workflow build` — Multi-Modality DAG Compiler (Slurm / GCP / Modal / Local)

Best for multi-assay patients (up to 7 concurrent DNA/RNA/scRNA/VDJ modalities) on Slurm HPC or custom cloud `RuntimeProfile` YAML files.

```bash
# Compile workflow_spec.json + runplz script without launching workers
magnetar workflow build \
  --manifest patient.yaml \
  --profile hpc-slurm.yaml \
  --preflight \
  -o ./wf_out

# Compile, run strict preflight, submit via runplz, and run Vaxrank when done
magnetar workflow build \
  --manifest patient.yaml \
  --profile hpc-slurm.yaml \
  --submit --run-vaxrank \
  -o ./wf_out
```

See [Workflow DSL & Runtime Profiles](dsl.md) for the `RuntimeProfile` YAML schema.

### 3. `magnetar cloud launch` & `magnetar cloud run` — Sharded Multi-Wave GCP Engine

Best for fast (`<60m`) paired WGS + RNA runs on Google Cloud using automatic chromosome sharding, CRAM v3.1 handoffs, Parakeet CN/clonality, and self-terminating GCE controller VMs.

```bash
# Local zero-spend fixture smoke test (verifies alignment, MM/ML tags, handoff integrity)
magnetar cloud run fixture --directory ./smoke --image magnetar-smoke:local

# Offline cost, equivalence, and locality plan (no VMs created)
magnetar cloud run plan \
  --directory ./plan \
  --manifest patient.yaml \
  --project MY_PROJECT \
  --subnet MY_SUBNET \
  --storage gs://my-results/patient01

# Launch an autonomous, self-terminating GCE controller VM with live progress console
magnetar cloud launch \
  --manifest patient.yaml \
  --project MY_PROJECT \
  --zone us-east1-b \
  --subnet MY_SUBNET \
  --remote-subnet regions/us-central1/subnetworks/MY_REMOTE_SUBNET \
  --storage gs://my-results/patient01 \
  --scratch-storage gs://my-scratch-0day/patient01 \
  --baked-env gs://magnetar-images-us-east1/latest-grch38-gencode49.yaml
```

### Choosing the worker count

With `--pipeline-profile auto` or `ultra`, the controller plans the DNA workers and whole-chromosome shards together. The default `--optimize balanced` trades elapsed time against cost. Use `speed` or `cost` for other tradeoffs.

- `--wave1-chunks N` requests one to four CPU workers **per DNA assay**. For example, `2` uses four DNA workers and one RNA worker. Use `1` to disable splitting. Each worker scans its entire input. Automatic splitting requires verified sizes, a full-genome job and at least one DNA input of 30 GiB or more.
- `--somatic-shards N` sets the Wave 2 shard count independently. Each shard merges its own parts. Repeat `--remote-subnet` to authorize additional GPU regions.
- On full ultra runs, `--emit-per-chrom-cram` writes separate files per chromosome and delays GPU requests until both DNA deliveries finish. The controller refreshes capacity, packs the measured files, checks the budget again and writes `topology-plan-wave2.json`. RNA continues while the controller replans. The default path keeps prewarming enabled.
- Check `topology-plan.json` for predicted cost and elapsed time. Full runs also check live quotas, then write `topology-plan-live.json` and refresh `budget.json` if placement changes. Explicit counts still have to fit quota and `--limit-usd`. These checks use estimates and cannot enforce an exact cloud bill.

The fused cloud caller accepts matched PacBio HiFi or matched Oxford Nanopore whole-genome DNA with PacBio Kinnex RNA. Oxford Nanopore requires CPU alignment in the ultra profile. Its model selection is covered by command tests. Its end-to-end performance has yet to be measured. See the [validation scope and cost model](benchmarks.md#wave-1-alignment-workers).

- **Internal I/O format**: uses CRAM v3.1 for Wave 1→2 WGS handoffs, enables parallel GCS composite uploads when `--scratch-storage` has 0-day soft-delete, and streams generation-pinned GCS inputs directly.
- **Cross-region egress protection**: tracks cumulative cross-region transfer across all stages under a configurable budget (default `512 GiB`, overridable via `--max-cross-region-gib` or `MAGNETAR_MAX_CROSS_REGION_RUN_GIB`) and degrades gracefully back to home-region placement as the cap approaches.

---

## All Subcommands by Workflow Stage

### Start & Validate

| Command | Purpose |
|---|---|
| `magnetar doctor` | Check local binaries, containers, and optional Python packages |
| `magnetar intake` | Auto-classify URIs from vendor PDFs (BostonGene/Tempus), directories, or cloud buckets into a manifest |
| `magnetar preflight` | Validate URIs, R1↔R2 pairing, BGZF EOF markers, BAM/CRAM headers, and genome build alignment |
| `magnetar presets` | List named tool presets (`auto`, `openvax`, `openvax-v1`, `mhc-rna`, etc.) |
| `magnetar tools` | Inspect curated tools, Python stack & worker-tool versions (`--versions [--check-updates]`), execution policies, or a saved `workflow_spec.json` |
| `magnetar schedule` | Plan hardware, sharding, and CPU/GPU tool choices under target latency and budget caps |

### Post-Process & Biological QC

| Command | Purpose |
|---|---|
| `magnetar finalize` | One-stop post-NGS command: reconcile VCFs, run `sleuth` QC + truth benchmark, assemble inputs, and run Vaxrank |
| `magnetar assemble` | Collect finished outputs into `vaxrank_inputs.json` / `vaxrank_input_manifest.json` (optional `--run-vaxrank`) |
| `magnetar consensus` | Reconcile multi-assay somatic SNV/indel and SV VCFs without pooling raw BAMs |
| `magnetar sleuth` | Holistic biological QC: sample swaps, TiN, replicate concordance, [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) lineage panels, and [`trufflepig`](https://github.com/pirl-unc/trufflepig) deconvolution |
| `magnetar sample-report` | Generate a self-contained zero-JS HTML/SVG + YAML patient QC and tumor profile report |
| `magnetar purity` | Inspect (`purity inspect`) or resolve (`purity select`) shared `openvax2.purity_evidence.v1` records |
| `magnetar benchmark` | Score called somatic SNV/indel or SV VCFs against a reference truth VCF |
| `magnetar compare` | Compare two pipeline runs (for example modern `magnetar` vs legacy `openvax-v1`) |

### Operations & Diagnostic Utilities

| Command | Purpose |
|---|---|
| `magnetar status` | Inspect a workflow directory or serve the live progress dashboard (`--serve`) |
| `magnetar report` | Render an end-of-run execution report (machines, tools, timings, data volume) |
| `magnetar estimate` | Simulate workflow latency and cost offline |
| `magnetar inventory` | Read approved GCE and EC2 machine catalogs without provisioning workers |
| `magnetar cleanup` | Preview expiry of completed temporary handoff artifacts |
| `magnetar route-check` | Verify a downstream tool's read-subset safety contract |
| `magnetar rna-subset` | Build an opt-in semantics-preserving antigen-locus RNA subset BAM/CRAM |
| `magnetar smoke-test` | Run the offline mini-dataset integration harness |

---

## Configuration & Environment Variables

Cloud execution policy limits (`magnetar.CloudExecutionPolicy`) and common paths can be configured without modifying code:

| Environment Variable | Default | Purpose |
|---|---|---|
| `MAGNETAR_SCRATCH_STORAGE` | `--storage` | Default `gs://` prefix for ephemeral Wave 1/2 scratch handoffs (ideally a 0-day soft-delete bucket) |
| `MAGNETAR_MAX_CROSS_REGION_RUN_GIB` | `512` | Cumulative run-wide cross-region egress cap (GiB) before degrading to home-region placement (overridden by `--max-cross-region-gib`) |
| `MAGNETAR_MAX_CROSS_REGION_STAGE_GIB` | `256` | Per-stage cross-region input byte ceiling (GiB) |
| `MAGNETAR_MAX_CROSS_REGION_RUN_USD` | derived (`10.24`) | Optional explicit run-wide cross-region egress cap in USD |
| `MAGNETAR_CROSS_REGION_RATE_USD_PER_GIB` | `0.02` | Inter-region transfer price used for locality and budget calculations |
| `MAGNETAR_VAXRANK_BIN` | `vaxrank` on `PATH` | Default path to the `vaxrank` executable |
