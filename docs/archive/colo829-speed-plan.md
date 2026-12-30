# COLO829 from PacBio reads to verified results in under an hour

**Target 57 minutes, with 3 minutes in reserve.** This is a budget for
engineering work. No run has demonstrated these times. The [v7
baseline](../benchmarks.md#elapsed-time) took 6 h 19 min 29 s through the
audit, including retries. Its first successful DeepSomatic invocation
alone took 146.4 minutes. Scheduling alone cannot close the gap.

## Gap on the current graph

The [December 20 run](colo829-h100.md) took **4 h 07 min 57 s** from first
fetch through verified delivery, including one ranking failure and
recovery. That leaves **3 h 07 min 57 s** to remove. The [December 19 run](colo829-rerun.md#second-run)
took 4 h 37 min 58 s.

The next experiment should address three delays.

1. **Profile DeepSomatic.** Two H100s brought DeepSomatic down to 1 h 20 min
   14 s of command time and 1 h 39 min 19 s through delivery. Profile
   CPU preparation, queue depth and transfer stalls before scaling to
   more devices. Benchmark the same pinned intervals, then check all
   calls and downstream rankings on the full dataset.
2. **Speed up alignment and publication.** From first fetch, normal alignment
   through delivery took 46 min 40 s. The indexed normal BAM alone spent
   about ten minutes in publication. Measure faster upload and local
   scratch alongside a larger RNA worker. Even instant somatic calling
   would leave RNA at 83 min 25 s and full phase delivery at 132 min 45 s.
   An early HiPhase checkpoint can release scoring when all its other
   inputs are ready. Severus remains mandatory for the final result.
3. **Prepare references before allocating ranking GPUs.** Use verified
   prebuilt reference indexes and models. The CPU evidence job spent
   12 min 46 s preparing its software and models, and the successful
   ranking worker spent 11 min 12 s on setup and inputs. One Isovar
   extraction took 11 min 40 s. Measure scoring and report generation
   separately and verify both HLA conditions after every change.

One possible **unverified budget** for the current dependencies follows.
Each interval includes data movement and verification. It assumes enough
capacity to start independent stages together.

| Deliverable | Minutes allowed | Due by minute |
|---|---:|---:|
| Normal and tumor alignments, concurrent | 16 each | 16 |
| RNA, quantification and fusions | 38 | 38 |
| DeepVariant | 8 | 24 |
| Joint HiPhase through verified checkpoint | 17 | 41 |
| DeepSomatic | 25 | 41 |
| Severus and final phase delivery, overlapping ranking | 16 | 57 |
| Both rankings, audit and final publication | 16 | 57 |

At minute 41 the indexed phased VCF, somatic calls and RNA must all
be ready. If the checkpoint is unavailable, the full phase delivery must
meet the same deadline. The workflow finishes when both concurrent
branches verify. The three current experiments are
[dynamic CPU and GPU scheduling](https://github.com/openvax/magnetar/issues/59),
[DeepSomatic acceleration](https://github.com/openvax/magnetar/issues/60) and
[one Isovar extraction for both rankings](https://github.com/openvax/magnetar/issues/51).

## What counts

Use the same three source BAMs. The [rerun](colo829-rerun.md) measured
124.16 GiB in the pinned objects and 34,450,560 primary reads after reset.
Track object sizes, alignments and reads separately. Reset both whole genomes
and the Kinnex RNA, retain the same loci, filters, expression, HLA inputs
and ranking settings. Keep both ranking passes and the independent RNA,
phasing, structural variant and QC outputs. Never reuse a patient-derived
alignment, call set, expression table, candidate or prediction. Prebuilt
images, model weights and reference indexes are allowed. Report that setup
and worker provisioning time and cost separately.

Start a monotonic driver clock at the first input download. Include every
transfer, queue, retry, sort, index and report. Record a split when all
three local tables pass validation, then stop after the output manifest
and checksums verify in the results bucket. Also record the elapsed time
from the initial submission so provisioning delays remain visible.
Require **both** verified splits under 3,600 seconds.

## Earlier plan with separate HiPhase and Severus stages

| Work | Earliest start → deadline (minutes) | Budget | v7 duration | Experiment |
|---|---:|---:|---:|---|
| Download and validate the three inputs | 0 → 2 | 2 | 1.2 min download | Parallel reads from the source region. Verify sizes, headers and read tags. |
| Normal and tumor WGS in parallel | 2 → 17 | 15 each | 33.2 + 32.2 serial | Separate CPU workers. Compare vectorized and stock builds. Include reset, sorting, merge, indexes and handoff. |
| Kinnex RNA, quantification, fusions, QC | 2 → 32 | 30 | 24.1 + up to 5.4 | Independent worker. Feed collated reads to quantification while generating the coordinate-sorted BAM. |
| DeepVariant | 17 → 25 | 8 | 33.9 | Start as soon as the normal BAM is ready on its own GPU allocation. |
| DeepSomatic | 17 → 41 | 24 | 146.4 | Start on receipt of both BAMs. Compare GPU configurations below. |
| Joint HiPhase | 25 → 39 | 14 | 22.8 | Needs both BAMs and the germline calls. Measure I/O and compute separately. Preserve phase blocks. |
| Severus | 39 → 50 | 11 | 13.0 | Use haplotagged BAMs. Overlap with ranking and gate the final audit. |
| Filter and prepare evidence | 41 → 42 | 1 | 0.21 | Same coding and germline windows. Start when RNA, somatic calls and phasing are ready. |
| Isovar, Topiary and Vaxrank | 42 → 54 | 12 | 45.8 | Compare spawn-based extraction and batched GPU scoring. Time both HLA conditions concurrently, including reports. |
| Audit and deliver | 54 → 57 | 3 | 2.5 from audit to last published PDF | Verify the three tables, QC, constructs and report. Publish compressed outputs, then verify the manifest. |

For v7 the ranking command consumes the small-variant VCF, phased germline
context, RNA and expression. It does not consume the Severus VCF. Keep
Severus in the final validation. If an experiment adds SV-derived candidates,
move the join before ranking and revise the budget.

The long path is 2 + 15 + 24 + 1 + 12 + 3 = 57 minutes. The alternate
germline path reaches the ranking join at minute 39, leaving only two
minutes of slack there. Keeping v7's HiPhase time would push the finish to
63.8 minutes even if all other targets held. A 30-minute DeepSomatic
stage alone would push it to 63 minutes.

## Keep accelerators fed without exhausting memory

The saved v7 `telemetry/metrics.jsonl` covers GPU-C. Within the successful
03:52:00–04:25:52 UTC DeepVariant interval, 135 polls × 4 T4s gave 540
device samples. Mean utilization was **41.3%**, 33.7% of samples were
zero and 6.5% were at least 90%. Peak host memory in use on the VM was
about 311 GiB across all processes. That leaves little headroom on a
340 GiB host if reproduced. The samples do not measure kernel occupancy
or isolate the caller's RSS. They say nothing about the successful
DeepSomatic run on GPU-D or the later ranking step.

The [T4 rerun](colo829-rerun.md) captured both callers at ten-second
intervals. DeepSomatic averaged 27.9% across the four devices between
the first and last GPU memory use. Run a matched interval comparison,
including a slow region and its flanks, before spending on a faster GPU.
Compare total reads processed, CPU time, peak host memory, device
utilization, transfer time and calls near interval boundaries. Any
partitioning strategy must also pass a complete whole-genome comparison.

**Optimize verified output per minute and per dollar.** Aim for near-full
GPU utilization during sustained GPU work. Record each device's utilization
and allocated VRAM every second, plus host available RAM, worker RSS,
CPU, disk and network rates, input queue depth in bytes and wait time.
Report startup, steady state, tail and allocated idle time separately.
Profile kernel occupancy on a short replay if throughput stalls despite
high device utilization. Release a worker when its consumer has verified
the handoff, or reuse it for a compatible ready job when supported.

| Observation | Next action |
|---|---|
| Idle GPUs and an empty ready queue | Prefetch the next input, parallelize decompression, interval preparation or RNA evidence extraction. Check network and disk first. |
| Inputs ready, low GPU use | Inspect transfer gaps and CPU launch overhead. Batch more compatible examples and overlap pinned transfers with computing the previous batch where the API permits. |
| Near-full GPUs, growing queue | Stop producers at the byte limit. Reuse spare CPU for independent work. Add devices only after a scaling test. |
| Shrinking RAM or VRAM margin | Stop admitting optional work. Drain buffers and reduce the next batch. Do not automatically retry an allocation failure with more parallel processes. |

### Pipeline and scheduling experiments

- **Start work as data arrives.** Stream reset → FASTQ → alignment → sort
  with bounded pipes. Start normal, tumor and RNA independently. Feed a
  separate collated RNA branch for quantification. If one consumer stalls,
  spill a bounded segment to local NVMe or pause the producer. Check all
  exit statuses and bytes before marking any output complete.
- **Keep random-access boundaries.** Publish sorted BAMs and indexes
  together after validation. Prefetch shared references and model weights
  while CPU alignment runs. Start DeepVariant as soon as the normal BAM is
  verified. Start DeepSomatic once both genomes are ready. Do not treat a
  partial BAM as a seekable input. For Parabricks measure supported tuning
  options on the pinned build. Avoid running multiple large caller processes
  on one host to raise utilization.
- **Stream scoring where the API permits.** Have CPU workers extract
  variant evidence for batch N+1 while the GPU scores N and a writer
  compresses N−1. Start with two bounded buffers. Deduplicate identical
  predictor inputs across variants and HLA scenarios only when the full
  model inputs match. Restore per-variant associations and run the global
  ranking after all batches finish. Validate ties, scores and peptide order
  against the serial path.
- **Reserve resources for the critical path.** Size CPU pools after reserving
  threads for decompression, launch, transfers and writing. Admit short QC,
  checksumming and compression jobs on spare cores only when CPU, RAM,
  disk and bandwidth allow. Pause optional jobs first if GPU input dries up.
  Keep GPU workers exclusive until device isolation is proven.
- **Measure before increasing concurrency.** Start with a 20% safety
  margin on host RAM and each GPU. Reserve measured peak working sets
  plus queues and runtime overhead. For example, 217 GiB on a 340 GiB
  host leaves at most 55 GiB for everything else under that policy.
  If the measured 311 GiB aggregate on GPU-C recurs, isolate the caller
  or increase host memory. Tune batch size one step at a time. Recheck
  with the largest observed inputs as well as the median.

The scheduler can prioritize fitting GPU jobs and fill remaining slots
with CPU jobs under declared budgets (see [execution](../execution-and-storage.md)).
Those limits are aggregate requests. They cannot observe pressure inside
a running process, share a specific host or provide per-device isolation.
The streaming queues, live feedback and scoring changes above are experiments
for the workers, Isovar and Topiary. Test those independently before
claiming a speedup.

## Select the GPU by elapsed time

Keep the source, scratch and destination in `us-east1`. First try
`us-east1-b`, where the [zone catalog](https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones)
lists A2 Standard and G2. The project reported quota for 16 A100 (40 GB)
and 32 L4 devices on December 18, 2026. Verify quota, placement and actual
stock again before launching. Quota does not reserve a machine.

| DeepSomatic candidate | Host RAM | vCPUs | Why test it |
|---|---:|---:|---|
| `a2-highgpu-4g` · 4 A100 | 340 GiB | 48 | First choice to measure. The container limit is 276 GiB. The T4 run peaked at 236.13 GiB. |
| `g2-standard-96` · 8 L4 | 384 GiB | 96 | Compare sustained throughput, host preprocessing, initialization and cost. |
| `a2-highgpu-8g` · 8 A100 | 680 GiB | 96 | Test only if the four-card run is GPU-bound and scaling could meet the deadline. |

No matched PacBio timing is available for one or four A100s or eight
H100s. [NVIDIA's Table 1](https://developer.nvidia.com/blog/shrink-genomics-and-single-cell-analysis-time-to-minutes-with-nvidia-parabricks-and-nvidia-blueprints/)
reports 54.32 minutes on two H100s and 35.13 on four for 50× Illumina
tumor-normal DeepSomatic. That 1.55× gain from doubling the GPU count
applies to that workload. An eight-H100 comparison needs its own
capacity, pricing and transfer checks.

[Machine specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)
give a single A100 on A2 Standard 85 GiB of host memory and the four-L4
G2 machine 192 GiB by default. Both are below the observed T4 peak.
Test individual L4s for the two concurrent scoring jobs. Spend on faster
GPUs only where profiles show that GPUs limit throughput.

1. **First prove correctness without a full allocation.** Verify the actual
   tool versions, options and immutable images. Test a small paired fixture
   through independent workers, publication, checksum-verified downloads,
   final collection and all three real output writers. The generated driver
   still needs [benchmark parity](https://github.com/openvax/magnetar/issues/29).
   A successful offline placement check is insufficient.
2. **Compare identical workloads.** On the two machine types run the same
   pinned Parabricks implementation on identical representative regions,
   including high-depth and difficult sequence. Use a single process per
   caller and avoid the failed v7 partition mode. Measure startup, region
   throughput, host RAM, GPU occupancy, I/O and delivery. Check normalized
   call concordance. Include launch/transfer overhead once per projected
   full job. Check the projection on a held-out region. Do not assume linear
   scaling from one interval or from GPU specifications.
3. **Choose the least expensive qualifying configuration.** Require a
   conservative whole-genome projection of at most 24 minutes for somatic
   calling, 8 for germline calling, and a separate 12-minute paired ranking
   replay. If no machine qualifies, identify whether preparation, compute
   or storage dominates before testing another shape. Only explore regional
   sharding after proving boundary handling and whole-genome equivalence.
4. **Time one fresh run.** Use a new run ID. Disable reuse and automatic
   retries. Record the worker type, binary versions, inputs, events and
   costs. Compare normalized calls, phasing, candidate order and constructs
   to v7. Inspect any difference before accepting a faster result. v7 had
   42,410 passing WGS calls, 480 coding calls, 1,132 nearby germline calls,
   164 passing SVs, 209 ranked candidates and all five assay peptides in
   Isovar and Topiary. Report elapsed time even on failure.

## Spending guard

The [runplz offline pricing change](https://github.com/pirl-unc/runplz/pull/306)
reproduced these estimates using the December 18, 2026 snapshot and
1,000 GiB of zonal pd-ssd per VM. The example assumes that all billable
time, including startup and teardown, fits the stated interval.
The results cover one VM only.

| DeepSomatic worker | 24 billable minutes | 60 billable minutes |
|---|---:|---:|
| 4 A100 | $5.97 | $14.93 |
| 8 L4 | $3.29 | $8.24 |
| 8 A100 | $11.85 | $29.62 |

At these [machine](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
and [disk](https://cloud.google.com/compute/disks-image-pricing) rates the
four-A100 worker needs about 1.81 times the throughput of the eight-L4
worker to break even. If both meet the deadline, prefer the lower total
cost. If only one meets it, check the complete allocation against the
budget. These numbers exclude all other workers, separate scratch,
object storage and transfers. Recheck regional list prices and the project
billing agreement before spending.

Treat **$200 as the cap for all attempts together**. Reserve up to $40
for comparisons, $140 for the full allocation and $20 for storage, network
and teardown. These limits require a fresh price quote. Check [regional
rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
before each launch. Bound the sum of every worker's hourly price multiplied
by its maximum lifetime, including setup, disks and idle overlap. Include
transfer and storage bounds and subtract all earlier spend. Configure
[provider-enforced deletion](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)
and auto-deleting disks. Skip the launch if the total cannot be bounded
or the smoke test fails. Check for leftover instances and disks afterwards.

See the [paired run recipe](../colo829-recipe.md) for the benchmark driver and cloud prerequisites.
