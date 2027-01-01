# Run the paired COLO829 benchmark

Use the standalone [COLO829 benchmark script](../benchmarks/colo829.py) (which
invokes the general-purpose `magnetar.cloud_pipeline` engine on
[`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) and
evaluates COLO829 DIA-MS controls externally) for the v7 comparison. The generic
PacBio manifest example also explores other callers. The goal and baseline are in
the [speed plan](archive/colo829-speed-plan.md). This is a research integration benchmark.

## Verify the environment

Use Python 3.12, an editable Magnetar checkout, and `runplz==5.35.1`,
matching the cloud pipeline workers (`magnetar/cloud_pipeline/runner.py`,
`magnetar/cloud_pipeline/prebake.sh`) and CI (`.github/workflows/checks.yml`).
See [tool versions and compatibility](compatibility.md) for the full
version matrix across install floors, worker pins, and historical runs.
For a matched r30 comparison, use `--wave1-chunks 2 --somatic-shards 5`
and leave per-chromosome delivery off. Set `--pipeline-profile ultra` and
`--accelerator G4` to require Blackwell for both calling and ranking.
Supply only approved remote subnets. Reject mismatched machine sizes when
comparing with r30, since the pin constrains the GPU family only.
Use a separate output prefix per run.
Compare the pinned image with and without `--reuse-rna-reads` on the same
CPU and GPU shapes. The previous worker image requires its matching
controller revision. A full launch checks for newer Python releases
without updating packages during the run.

`--reuse-rna-reads` requires CPU RNA alignment and a verified spearfish
index. It stores an auxiliary-tag-free FASTQ in the worker scratch directory
until quantification finishes. The copy is limited to the smaller of
128 GiB and half the initial free scratch space. A failed copy fails the
stage. The worker still checks the primary read count after alignment.
Compare transcript and gene counts, junctions, RNA evidence, control
peptides and ranked source windows before treating a faster run as
equivalent. The retained FASTQ never enters the published artifacts.

The driver uses a static cost guard.
GPU placement can wait up to 120 seconds for confirmed capacity shortages
across eligible zones. Probes return immediately on exhaustion. Jobs that
have already started are never resubmitted by this policy. Consumers can
fetch two files concurrently. They check the size and verified SHA-256
from runplz, hashing locally if the transfer lacks a verification record.
The optional shared quota database applies to generated drivers.
Run from the repository root. Supply a private output directory outside
the checkout. Build a [small local Docker image](local-smoke-tests.md)
with samtools, minimap2, and `runplz==5.35.1` for the paired test.

## Profile selection (`auto`, `ultra`, `fast`, `legacy`)

- Both `magnetar cloud run` / `benchmarks/colo829.py run` and
  `magnetar cloud launch` / `benchmarks/colo829.py launch` default to `--pipeline-profile auto`,
  which selects the `ultra` workflow for full WGS runs and plans the DNA
  workers and whole-chromosome shards. Each shard runs on one of the
  `call_phase_shard_*` workers (DeepVariant + DeepSomatic + LongPhase/HiPhase + Severus +
  CN bins + `±10 kb` translocation sidecars, with early small-variant
  checkpoints) -> `rank_unified` (single-GPU primary `vaxrank==4.13.1` pass +
  Sleuth with paired DNA/RNA donor fingerprinting + YAML reports & audit). Post-hoc
  COLO829 DIA-MS peptide recovery (5 confirmed Biognosys DIA-MS epitopes, 274 searched
  candidate proteins / 211 loci, and BRAF/CDKN2A sentinels saved in
  [`benchmarks/colo829_ms_truth.yaml`](../benchmarks/colo829_ms_truth.yaml) and
  [`benchmarks/colo829_searched_candidates.tsv`](../benchmarks/colo829_searched_candidates.tsv))
  plus optional HLA-LOH counterfactual checks run via
  `python benchmarks/colo829.py evaluate <rank_dir> [--with-subline-loh-check]`.
- `--pipeline-profile fast` runs whole-genome alignment + sharded `DeepSomatic`
  -> `somatic_gather` -> single-GPU `rank_unified` (`vaxrank==4.13.1`).
- `--pipeline-profile legacy` preserves the historical Dec 20 split CPU
  `evidence` -> GPU `rank` parity baseline (`vaxrank==3.134.0`).
- Active cloud workers run Clara Parabricks `4.8.0-1`
  (`nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1@sha256:44206e2b...3c`);
  historical Dec 18–20 runs used Parabricks `4.6.0-1`.

```sh
python benchmarks/colo829.py run fixture --directory "$directory" --image magnetar-smoke:local
```

This runs three isolated workers, streams reset reads to two mapping
partitions each, checks primary counts and indexes, publishes only
declared intermediate files and checks read identity and MM/ML tags
on a fourth worker. Save the resulting submission.json as the fixture
receipt. It tests the alignment and handoff path. It excludes the GPU
callers and reports.

## Automatic I/O policies (CRAM handoffs, streaming reads, composite uploads)

The scheduler selects optimal I/O transport settings automatically without
requiring manual flags:
- **Wave 1->2 WGS handoffs**: Cloud runs emit compact CRAM v3.1 shards (72.5%
  smaller than level-1 BAM and faster to decode onto Wave 2 Local NVMe); local
  fixtures stay BAM.
- **Sequential read streaming**: Whole-genome runs automatically stream
  generation-pinned GCS inputs (up to four concurrent 8 MiB ranges verified via
  CRC32C) whenever every alignment input carries a GCS CRC32C hash, while
  `--subset-contigs` automatically switches to BAI-guided range slicing.
- **Parallel GCS composite uploads**: The driver queries the scratch bucket's
  soft-delete policy before launch and automatically enables 16-part composite
  uploads when soft-delete retention is verified at `0s` (keeping composite
  uploads disabled if soft-delete is enabled or unreadable).

The reference and GTF remain local files. Downstream random-access
consumers still require published alignments and their indexes. The
[December 19 run](archive/colo829-rerun.md#second-run) exercised streaming
on the full input, alongside other execution changes.

## What schedules each step?

Magnetar maintains the workflow dependencies and checks available stage
slots, CPU, GPU and host memory limits before dispatch. The COLO829 driver
uses at most four active stages and a 16-GPU limit per workflow. It does
not set aggregate CPU or host RAM limits across VMs. Each stage requests
its own machine. runplz launches the jobs, monitors them and verifies
delivery. The same Magnetar dispatcher runs the local fixture.

When ready jobs compete for slots, the dispatcher favors the longest
remaining chain of dependencies. It can backfill with smaller jobs while
a large one waits. After four bypasses the pool drains enough to admit
the waiting job. The count measures dependency depth, not predicted time.

Each worker separately schedules setup and scoring subprocesses. It
reserves two CPUs and 20% of host and device memory for headroom, with
eight transfer slots and an 800 GiB scratch budget on the 1,000 GiB disk.
Live memory, scratch and device observations can reduce those budgets.
Missing observations leave the declared caps in force. The worker records
starts, waits, observed capacity and releases in `admission.jsonl`.
A scoring process keeps its device until it exits, including the CPU-only
part of a call. GPUs are never pooled between VMs. The tools manage
their own threads and CUDA streams.

### Overlap ranking with Severus

The GCP recipe enables overlap automatically when the only phase outputs
the CPU evidence stage needs are `phased.vcf.gz` and its index. Check `phase.plan.json`
for the eligible files and consumer. Adding an SV or summary input makes
ranking wait for the full phase delivery. The same applies to a single
worker slot, scattered stages, retries or an unrecognized tool.

HiPhase must close the VCF and the worker must check its index before
publishing the pair. Ranking uses indexed region queries. Severus can
run on the two worker-local haplotagged BAMs during publication. The
scheduler never infers readiness from the existence of a partial VCF.

The driver checks for a run- and attempt-specific manifest when both RNA
and somatic calling have finished. A committed pair can release ranking
about five seconds after it becomes visible, subject to resource limits.
The ranking worker fetches the exact generations and verifies checksums.
If scratch publication fails or the marker is missing or unreadable,
ranking waits for final delivery. A malformed manifest fails validation.

The phase worker retains its resources until it finishes. Its final
publication must agree with the early file sizes and checksums. A late
Severus failure still fails the workflow. Treat a ranking receipt as partial
until the whole submission succeeds. The driver saves `phase-early.json`
when it uses the checkpoint. The phase output includes the runplz
`phase-checkpoint.json` receipt for the temporary copy under
`scratch/phase/runs/<run-id>/attempts/<attempt-id>/`. Apply scratch cleanup
only after the last reader finishes.

The [December 19 timing](archive/colo829-rerun.md#second-run) left more than
34 minutes between phase completion and somatic delivery. Overlap would
have saved no time in that run. It helps when somatic and RNA results
are ready while Severus is still running.

### Extract RNA evidence once

After the verified phase, somatic and RNA inputs arrive, an N2 CPU worker
prepares the coding and nearby germline VCFs and runs the pinned Vaxrank
entry point through Isovar. The scoring VM is requested only after the
CPU result is verified. Both scoring processes replay the complete native
Isovar results. They separately apply the HLA policies, write reports
and record their evidence keys. The native CLI still opens the BAM on
the scoring VM, so this saves the second assembly but still transfers
the alignment. Model setup takes place on both workers.

This transport is private to a single trusted invocation. It uses
Python pickle for the complete object graph, including negative evidence,
read names and phasing. Never load a supplied or cached pickle. The
driver requires the SHA-256 from the trusted CPU job result to match
the versioned publication. Each scorer independently checks the file
against that digest and checks versions, input identity, ordered variants
and filter settings before decoding. Treat the worker, result channel
and local driver directory as trusted. The snapshot is limited to 8 GiB
and goes to temporary storage. A version mismatch stops the benchmark.

An eight-variant COLO829 fixture produced identical Isovar and ranked
CSVs in both policies with and without reuse. All eight rows and 105
evidence columns matched. Each ranking contained seven rows and 40
columns. A complete PacBio run is required to determine elapsed savings.

## Plan without launching

Start from examples/pacbio_wgs_kinnex.yaml. Use the three v7 **aligned**
inputs from the COLO829 catalog. Use `bam` and `realign: true` for
each. Use the 2024 Q4 SPRQ pair and UW Kinnex FLNC, GRCh38 and GENCODE
v44. Set `--project`, `--subnet` and `--storage` explicitly. The project
needs private egress, OS Login/IAP access and a worker identity with
read access to the inputs and read/write access to the destination.
Planning verifies five nonempty object generations, three headers
and bucket locations. It writes jobs and offline placement plans.
Workers default to a 1,000 GiB pd-ssd, private networking, on-demand
capacity, zero automatic workflow retries and provider-enforced deletion.

```sh
options=(--directory "$directory" --project "$project" --subnet "$subnet"
  --storage "gs://$bucket/benchmarks" --manifest "$manifest" --limit-usd 200
  --zone us-east1-b --accelerator A100)
python benchmarks/colo829.py run plan "${options[@]}"
```

The static cost guard assumes on-demand Linux in us-east1 and rounds
up the [machine](https://cloud.google.com/products/compute/pricing/general-purpose),
[GPU](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
and [disk](https://cloud.google.com/compute/disks-image-pricing) list rates
reviewed on 2026-12-18. It charges every worker its full lifetime plus
two minutes, adds prior spending and sets aside $25 for regional storage,
network and contingency. It is a planning check. Cloud billing does
not enforce that dollar ceiling. Recheck current costs, quota, IAP,
[regional transfer and soft delete](https://cloud.google.com/storage/pricing)
before paid use. Include previous attempts in `--prior-usd` on each launch.

## Choose an available GPU

The default `--accelerator auto` compiles each eligible worker separately.
The example above pins A100 to keep a timing comparison on one GPU model.
Use `auto` for a run that can finish on another available machine.

| Stage | Order of on-demand requests |
|---|---|
| DeepSomatic and the separate probe | 4 A100, 8 L4, 4 T4 |
| DeepVariant | 4 T4, 8 L4 |
| Two ranking passes | 2 T4, 2 L4 |

Each stage checks current quota through runplz when ready. By default,
placements stay on the configured private subnet in us-east1. A100 uses us-east1-b.
Automatic placement checks [catalogs and forecasts](execution-and-storage.md#compare-approved-sites)
inside the approved group. Lower transfer cost wins, then listed machines,
then favorable fresh advice for the same purchase model. Ties preserve
zone order. Missing offers remain uncertain. The driver rechecks quota
before submitting and records the chosen order. Unknown quota at a
cheaper site blocks a paid transfer to a more expensive site. Only a confirmed stockout before worker creation permits another
machine. Timeouts, worker errors and delivery failures stop the run. If
quota cannot be verified, that candidate is skipped. Quota checks do not
reserve capacity or coordinate independent drivers.

The driver admits the largest CPU, RAM and GPU requests for each stage
and budgets the most expensive eligible deadline. Each actual worker uses
its own command, RAM cap, GPU count and deletion deadline. Inspect
`<stage>_<model>.plan.json` for each configuration and
`<stage>.placements.jsonl` for decisions. A successful probe never
reserves a future slot. Keep the fixed hardware option for benchmarking
and verify the exact GPU on the worker before comparing performance.

[Google capacity advice](https://docs.cloud.google.com/compute/docs/instances/view-vm-availability)
reports Spot obtainability and estimated uptime, or Flex-start wait
categories. Neither provides an on-demand queue forecast. The default policy uses
on-demand placements only. Expanding to a new GPU requires a checked
machine shape, tool and driver compatibility, a memory budget and pricing.

## Restrict a remote GPU to DeepSomatic

Use `--accelerator H100 --remote-subnet NAME` to pin two H100s.
With `--accelerator auto`, adding the same subnet option authorizes a
final two-H100 fallback after local choices run out of quota or return
confirmed stockouts. The subnet must already provide private
egress and IAP in us-central1. The subnet option authorizes cross-region
input reads and Flex-start with a 660-second queue per zone. The three
zones can add up to 33 minutes of queueing plus control-plane overhead.
Use `--provisioning spot` to opt into interruptible Spot instead (default `--provisioning auto` uses Flex-Start for G4/H100 and on-demand elsewhere). The ordinary `--subnet` and `--zone` stay
in us-east1. Automatic placement stays in the data region unless a
different site is explicitly authorized. Never interpret the H100 probe
as a reservation for the full job.

Only the somatic stage may use the remote worker in a full run. Its handoff
requires the two verified, generation-pinned DNA BAMs and their indexes.
The pinned reference is the fifth file. Before submitting the caller,
the driver checks this exact set against a 256 GiB total limit and writes
`regional-transfer.json`. At the [Cloud Storage North American
cross-region rate](https://cloud.google.com/storage/pricing) of $0.02/GiB,
a single read of the set costs up to $5.12 from the $25 reserve.
Retries, retrieval, [NAT](https://cloud.google.com/nat/pricing) and result
delivery are separate. There is no replica bucket. RNA and downstream
processing stay in us-east1.

Auto evaluates the whole runplz zone group before submission. It uses
actual input sizes and reserves up to 10 GiB for returned outputs at the
same conservative transfer allowance. The combined estimate is bounded
at $5.32. A missing or ambiguous route excludes the group. The driver
checks quota separately in each region. Watch `magnetar status DIRECTORY
--html --watch` to see candidate zones, transfer bounds and exclusions.
Use the same directory after completion to review the decisions.

Network readiness is a separate check. Validate DNS, package downloads
and authenticated storage access in the actual subnet before paying for
a GPU. Scope these checks to the worker image and identity. A successful
allocation alone cannot establish readiness.

The a3-highgpu-2g worker has 52 vCPUs and 468 GiB RAM. A single caller
uses two streams per device, ten CPU threads per stream and a 384 GiB
container cap. Confirm current [Flex-start](https://cloud.google.com/products/dws/pricing)
or [Spot rates](https://cloud.google.com/spot-vms/pricing)
against the $14 per hour planning allowance before launching. Preemption
ends the attempt. A one-H100 host falls below the current RAM requirement.

## Paid modes

`probe` starts a single GPU worker with a 25-minute deadline. It checks
GPU count, driver visibility, the Parabricks image, access to the pinned
inputs, and direct publication of a small receipt. `full` runs the complete
graph. Passing `--fixture-receipt` is optional (validated when supplied). The probe is a separate
billable submission. Choose the hardware only after verifying capacity.
The following commands are examples for an authorized benchmark budget.

```sh
python benchmarks/colo829.py run probe "${options[@]}" --prior-usd "$prior"
python benchmarks/colo829.py run full "${options[@]}" --prior-usd "$updated_prior"
magnetar status "$directory/$run_id" --watch --html
```

Three alignment workers run concurrently. Normal completion releases
DeepVariant. Both DNA alignments release single-process DeepSomatic across
chr1 through chrY. Joint HiPhase consumes the normal callset and both
BAMs. Severus consumes both haplotagged BAMs on the same worker and
can [overlap ranking](#overlap-ranking-with-severus). RNA processing
uses name collation, oarfish genome projection and pbfusion, in parallel
with DNA processing. Coding ±25 and nearby phased germline ±10 kb filtering precede ranking:
`legacy` runs split CPU evidence extraction followed by concurrent dual-GPU
`rank_all5` and `rank_loh` passes (`vaxrank==3.134.0`), whereas `fast` and
`ultra` run `rank_unified` on one GPU (`min_gpus=1`, `vaxrank==4.13.1`)
using a single primary `all-five` pass plus native `hla-loh` replay. Active
workers use Parabricks `4.8.0-1` (`worker.py:IMAGE`; historical Dec 18–20
runs used Parabricks `4.6.0-1`). See the
[Parabricks DeepSomatic documentation](https://docs.nvidia.com/clara/parabricks/latest/documentation/tooldocs/man_deepsomatic.html)
for interval selection. Full run inputs are downloaded fresh.
Each worker records its versions and GPU workers sample usage.

The driver retains receipts and metrics. The benchmark audit checks
the Topiary peptide column for exact targets, and scans only protein
sequences in Isovar and amino acid windows in Vaxrank. Predicted effects
are counted separately. A sequence match cannot establish presentation.
See the [paired T4 measurements](archive/colo829-rerun.md) and the [two-H100 comparison](archive/colo829-h100.md), including a ranking retry after the evidence moved between machines.

Inspect the individual destination
manifests for object names, versions, bytes and SHA-256. The three
alignment handoffs, evidence handoff and early HiPhase copy are temporary. The driver
tracks each successfully published checkpoint even if ranking waited
for final delivery. After verification use [explicit cleanup](execution-and-storage.md#release-temporary-publications).
A hold on `phase` protects its checkpoint. The final callsets and
diagnostics remain in the retained destination.
Compare counts, normalized calls, phasing, candidate order, peptides,
constructs and PDF to v7 before drawing a speed conclusion. Worker
timestamps use UTC and depend on synchronized clocks. Driver elapsed time
includes provisioning. The first input download split excludes initial
worker preparation and includes subsequent setup and publication.

### When faster capacity is unavailable

The A100 plan uses four A100s for DeepSomatic, four T4s on n1-highmem-96
for DeepVariant, and two T4s for ranking. This isolates the somatic
comparison from past L4 placement failures. The caller keeps the PacBio
model and 24 intervals, with ten CPU threads per GPU and one stream per
GPU. The eight-H100 worker profile uses two streams and eight CPU threads
per stream on a 208-CPU, 1,872 GiB host. It is tested offline only. The
regional recipe has no eight-H100 placement or price. See the
[Parabricks DeepSomatic performance options](https://docs.nvidia.com/clara/parabricks/latest/documentation/tooldocs/man_deepsomatic.html).

Bootstrap overlaps verified transfers and GPU setup. Both callers use the
same image digest as the December 19 run. Compare `caller-timing.json`
with `admission.jsonl` and delivery times. For DeepSomatic compare both
ordered hashes in `somatic-fingerprint.json` and the full record count
with the baseline. Differences invalidate a speed comparison.

Ranking requests one device per HLA condition. The L4 plan uses a
g2-standard-24 with two L4s and 96 GB RAM for this step. The T4 plan uses
an n1-highmem-32 with two T4s and 208 GB RAM. These sizes are specific to
the two COLO829 passes. Measure peak host memory and device use again if
the candidate set, model, or concurrency changes. See the
[GCE GPU configurations](https://cloud.google.com/compute/docs/gpus).

`--accelerator T4` selects four T4s on n1-highmem-64 for somatic calling
and four on n1-highmem-96 for germline calling. To use n1-highmem-64
for germline too, include `--deepvariant-t4-cpus 64` in both `plan` and
`full`. This lowers the estimated germline worker allowance from $13.67
to $10.14 for the same 110-minute deadline. See the
[matched timings](archive/colo829-rerun.md#matched-deepvariant-comparison).
The somatic
worker has a four-hour limit including setup and delivery. The guard
charges separately attached GPUs at [$0.35 per card-hour](https://cloud.google.com/compute/gpus-pricing?hl=en).
Use this option to measure the workflow when A2 and G2 are unavailable.
The v7 T4 somatic call alone exceeded the one-hour target.

### Check fusion input separately

Minimap2 can write compact CIGARs in supplementary alignment (SA) tags
even with `--eqx`. During a COLO829 run, pbfusion 0.6.0 reported panics
on these tags and still wrote a BED. The benchmark now checks for panics
as well as the process exit status. For fusion detection only, it
reconstructs each supplementary CIGAR from reciprocal records for that
read and read group, checking reference, position, orientation, MAPQ and
edit distance. A missing or ambiguous match excludes the whole group
from the fusion copy. Review `fusion-input.json` for these exclusions.
Ranking and expression still use the original alignment. Compare calls
to [the upstream pbmm2 Iso-Seq workflow](https://github.com/PacificBiosciences/pbfusion)
before interpreting a difference as biological.

### Inspect caller memory

Read the `caller` object in `germline.plan.json` and `somatic.plan.json`
before submission. Each plan leaves at least 64 GiB outside Docker.
All caller processes share one container limit. DeepVariant needs at
least 320 GiB inside the container for two processes and 512 GiB for
four in this recipe. The previous two-process allowance of 256 GiB
was below both observed peaks. The recipe rejects hosts smaller than
384 GiB for germline calling, including a2-highgpu-4g. DeepSomatic runs
as one process with a cap of 310 GiB or the available memory, whichever
is smaller. The 340 GiB A100 host therefore allows 276 GiB.

| Tool | Machine | GPUs | Processes × GPUs each | Container limit | Observed peak |
|---|---|---|---|---:|---:|
| DeepVariant | n1-highmem-96 | T4 | 2 × 2 | 560 GiB | 300.93 GiB |
| DeepVariant | n1-highmem-64 | T4 | 2 × 2 | 352 GiB | 273.84 GiB |
| DeepVariant | n1-highmem-96 | T4 | 4 × 1 | 560 GiB | 318.93 GiB |
| DeepVariant | g2-standard-96 | L4 | 2 × 4 | 320 GiB | Unknown |
| DeepSomatic | n1-highmem-64 | T4 | 1 × 4 | 310 GiB | 236.13 GiB |
| DeepSomatic | g2-standard-96 | L4 | 1 × 8 | 310 GiB | Unknown |
| DeepSomatic | a2-highgpu-4g | A100 | 1 × 4 | 276 GiB | Unknown |

The plan reports the highest recorded `prior_peak_gib` for this
release, stage, machine, partition count and CPU threads per stream.
A null value means the combination still needs measurement. The
`budget_gib` entry is a planning allowance. Peak memory can vary even
on repeated runs of the same sample.

DeepVariant defaults to two processes. On four T4s this sets
[`--gpu-num-per-partition`](https://docs.nvidia.com/clara/parabricks/tool-reference/tools/deepvariant)
to two. To reproduce the four-process control, use `--accelerator T4`
with `--deepvariant-t4-cpus 96 --deepvariant-max-partitions 4`. A host
with insufficient memory for four processes still runs two. The
eight-L4 worker has no measured peak. Review its cgroup counters before
reusing this profile for other inputs.

Check `caller-limits.json` for the configured limits and `caller-memory.jsonl`
for cgroup v2 samples taken every two seconds. Memory values are bytes.
The peak includes file cache. Compare anonymous memory and the OOM and
OOM kill counters before attributing a signal to memory pressure. The
worker prints the last observed sample to the log even on a caller error.
Samples may be unavailable on a different cgroup layout or after Docker
removes the container. An empty file means no observations.
