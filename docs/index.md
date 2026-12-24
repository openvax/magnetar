# Magnetar Documentation

`magnetar` is the heavy multi-modality cancer NGS pipeline for the [OpenVax](https://github.com/openvax) ecosystem. It turns raw or partially processed sequencing inputs across up to seven modalities (plus TIL scRNA VDJ/GEX) into reconciled, quality-checked inputs for [`vaxrank`](https://github.com/openvax/vaxrank), [`isovar`](https://github.com/openvax/isovar), and [`topiary`](https://github.com/openvax/topiary).

See the [COLO829 under-one-hour plan](colo829-speed-plan.md), [measured v7 timeline](benchmarks.md#elapsed-time), [T4 measurements](colo829-rerun.md) and [two-H100 measurements](colo829-h100.md).

See [live local integration checks](local-smoke-tests.md) for the paired read test and the small COLO829 ranking fixture.

Read about [purity, clone prevalence and mutant expression](clonality.md) across assays, sites and visits.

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
runplz >= 5.25.10    (per-stage containers, bounded .spawn() calls, Retries, local_nvme_gb/$RUNPLZ_SCRATCH, R2/GCS outputs)
   ├─ Short-read DNA (ILMN WES / WGS)  ─▶ align -> DeepSomatic / Mutect2 + Manta/DELLY + PURPLE + LILAC
   ├─ Long-read DNA (ONT / PacBio)     ─▶ align (uBAM MM/ML preserved) -> ClairS/DeepSomatic + Severus + hifiasm/minisv + modkit
   ├─ Bulk RNA (ILMN)                  ─▶ STAR (Pass-1 streaming) -> Arriba (-d SVs) + piscem -> Trufflepig + T1K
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
magnetar assemble   (canonical vaxrank_inputs.json -> openvax / vaxrank)
```

## Ecosystem Split

- **[`openvax/openvax`](https://github.com/openvax/openvax)**: Lightweight, zero-dependency CLI front door. Routes directly to `vaxrank` when VCFs + RNA BAM + HLA alleles already exist, and delegates heavy NGS work to `magnetar` when starting from FASTQs, BAM/CRAM/uBAMs, vendor PDFs, or multi-modality manifests.
- **[`openvax/magnetar`](https://github.com/openvax/magnetar)** (this repo): Heavyweight NGS orchestration, multi-modality consensus, holistic QC sleuthing, and `runplz >= 5.25.10` code generation. Core stays pure Python stdlib (zero mandatory third-party deps).
- **[`pirl-unc/runplz`](https://github.com/pirl-unc/runplz)**: Single execution backend across [Slurm HPC](https://slurm.schedmd.com/) ([Apptainer](https://apptainer.org/)/Singularity), [Google Cloud (GCP)](https://cloud.google.com/compute), [Modal](https://modal.com/), [NVIDIA Brev](https://brev.nvidia.com/), [AWS](https://aws.amazon.com/ec2/), [Google Colab](https://colab.research.google.com/), SSH, and local execution.
- **[`pirl-unc/pirlygenes`](https://github.com/pirl-unc/pirlygenes)** & **[`pirl-unc/trufflepig`](https://github.com/pirl-unc/trufflepig)**: Curated cancer/TME/immune-escape/parenchyma gene panels and bulk RNA deconvolution / cancer-type matching used by `magnetar sleuth`.

## Legacy Parity Mode (`openvax-v1`)

To sanity-check modern defaults against historical OpenVax runs, select the `openvax-v1` preset (`magnetar doctor --preset openvax-v1` or `magnetar run --preset openvax-v1 ...`), which runs classic `bwa-mem2` + `Mutect2` + `Strelka2` + `STAR` + `kallisto` / `salmon` + `LOHHLA` / `arcasHLA` and compares calls via `magnetar compare`.

## Guides

- [Live COLO829 Benchmarks & Speed Roadmap](benchmarks.md)
- [Scheduling and storage](execution-and-storage.md)
- [Tool versions and compatibility](compatibility.md)
- [Typed Stage & Tool Reference](stages.md)
- [Curated Tool Reference (Repos, Papers, Containers, GPU)](tools.md)
- [Patient YAML Manifests, Mirrors & Preflight](manifests.md)
- [Workflow DSL, Runtime Profiles & `runplz >= 5.25.10`](dsl.md)
- [CRAM-Native Chain & Methylation-Preserving uBAM Streaming](cram-and-ubam.md)
- [Holistic QC (`magnetar sleuth`) & Truth-Set Benchmarking](sleuth.md)
