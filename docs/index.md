# Magnetar Documentation

`magnetar` is the heavy multi-modality cancer NGS pipeline for the [OpenVax](https://github.com/openvax) ecosystem. It turns raw or partially processed sequencing inputs across up to seven modalities (plus TIL scRNA VDJ/GEX) into reconciled, quality-checked inputs for [`vaxrank`](https://github.com/openvax/vaxrank), [`isovar`](https://github.com/openvax/isovar), and [`topiary`](https://github.com/openvax/topiary).

## Start Here

New to `magnetar`? Follow these four guides in order:

1. **[CLI Guide (`cli.md`)](cli.md)** — Decide between `magnetar run`, `magnetar workflow build`, `magnetar cloud launch`, and `magnetar finalize`, with copy-pasteable zero-spend quickstarts and environment variables.
2. **[Patient Manifests & Preflight (`manifests.md`)](manifests.md)** — Write a `PatientManifest` YAML, configure multi-mirror storage (`gs://` ↔ `r2://`), and run `magnetar preflight`.
3. **[Workflow DSL & Runtime Profiles (`dsl.md`)](dsl.md)** — Separate scientific workflows (`@task` / `@workflow`) from Slurm/GCP/Modal cluster configuration (`runplz >= 5.30.0`).
4. **[Local Integration Checks (`local-smoke-tests.md`)](local-smoke-tests.md)** — Verify your local setup with zero cloud spend before launching full cohorts.

---

## Architecture

```
Patient YAML (patient: + samples:, brace ranges, mirrors, CRAM/uBAM)
   │
   ▼
magnetar preflight  (expand patterns, R1<->R2 lockstep, BGZF EOF, BAM/CRAM headers, build check)
   │
   ▼
WorkflowSpec DAG    (@task / @workflow DSL or compile_manifest_to_workflow + RuntimeProfile YAML)
   │
   ▼
runplz >= 5.30.0    (per-stage containers, bounded .spawn() calls, Retries, local_nvme_gb/$RUNPLZ_SCRATCH, R2/GCS outputs)
   ├─ Short-read DNA (ILMN WES / WGS)  ─▶ align -> DeepSomatic / Mutect2 + Manta/DELLY + Parakeet/PURPLE + LILAC
   ├─ Long-read DNA (ONT / PacBio)     ─▶ align (uBAM MM/ML preserved) -> DeepVariant/DeepSomatic/ClairS + LongPhase + Severus + modkit
   ├─ Bulk RNA (ILMN / Kinnex / ONT)   ─▶ STAR / minimap2 -> Arriba / pbfusion + piscem / oarfish+spearfish -> Trufflepig + T1K
   ├─ Single-cell RNA (10x / Kinnex)   ─▶ simpleaf / STARsolo+cellsnp-lite / skera->isoseq+pbfusion+oarfish+longcallR
   └─ TIL VDJ/GEX (optional)           ─▶ TRUST4 / Cell Ranger VDJ -> tcrsift
   │
   ▼
magnetar consensus  (cross-platform SNV/indel + SV reconciliation without pooling raw BAMs)
   │
   ▼
magnetar sleuth     (sample swaps, replicate agreement, clonal sharing, pirlygenes panels, Trufflepig context, truth benchmark)
   │
   ▼
magnetar finalize   (canonical vaxrank_inputs.json -> openvax / vaxrank)
```

---

## Ecosystem Split

- **[`openvax/openvax`](https://github.com/openvax/openvax)**: Lightweight, zero-dependency CLI front door. Routes directly to `vaxrank` when VCFs + RNA BAM + HLA alleles already exist, and delegates heavy NGS work to `magnetar` when starting from FASTQs, BAM/CRAM/uBAMs, vendor PDFs, or multi-modality manifests.
- **[`openvax/magnetar`](https://github.com/openvax/magnetar)** (this repo): Heavyweight NGS orchestration, multi-modality consensus, holistic QC sleuthing, and `runplz >= 5.30.0` code generation. Core stays pure Python stdlib (zero mandatory third-party deps).
- **[`pirl-unc/runplz`](https://github.com/pirl-unc/runplz)**: Single execution backend across [Slurm HPC](https://slurm.schedmd.com/) ([Apptainer](https://apptainer.org/)/Singularity), [Google Cloud (GCP)](https://cloud.google.com/compute), [Modal](https://modal.com/), [NVIDIA Brev](https://brev.nvidia.com/), [AWS](https://aws.amazon.com/ec2/), SSH, and local execution.
- **[`pirl-unc/pirlygenes`](https://github.com/pirl-unc/pirlygenes)**, **[`pirl-unc/trufflepig`](https://github.com/pirl-unc/trufflepig)**, & **[`pirl-unc/flyby`](https://github.com/pirl-unc/flyby)**: Curated cancer/TME/immune-escape/parenchyma gene panels, bulk RNA deconvolution, and unified Parakeet tumor CN/clonality/SV↔CN/HLA profiling.

---

## Guide Index

### Getting Started & Execution
- [CLI Guide](cli.md)
- [Patient YAML Manifests, Mirrors & Preflight](manifests.md)
- [Workflow DSL, Runtime Profiles & `runplz >= 5.30.0`](dsl.md)
- [Scheduling, Placement & Storage](execution-and-storage.md)
- [Local Smoke Tests](local-smoke-tests.md)

### Scientific Pipeline & QC
- [CRAM-Native Chain & Methylation-Preserving uBAM Streaming](cram-and-ubam.md)
- [Holistic QC (`magnetar sleuth`) & Truth-Set Benchmarking](sleuth.md)
- [Purity, Clone Prevalence & Mutant Expression](clonality.md)
- [Curated Tool Reference (Repos, Papers, Containers, GPU)](tools.md)
- [Typed Stage & Tool Reference](stages.md)

### Compatibility & Benchmarks
- [Tool Versions & Compatibility Matrix](compatibility.md)
- [Living Technical Report & COLO829 Benchmarks](benchmarks.md)
- [COLO829 Reproduction Recipe](colo829-recipe.md)

> **Legacy parity mode (`openvax-v1`):** To sanity-check modern defaults against classic OpenVax runs, pass `--preset openvax-v1` (`magnetar doctor --preset openvax-v1` or `magnetar run --preset openvax-v1 ...`) and compare outputs with `magnetar compare`.
