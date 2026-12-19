# Run the paired COLO829 benchmark

Use the checkout's [benchmark driver](https://github.com/openvax/magnetar/tree/main/examples/colo829)
for the v7 comparison. The generic PacBio manifest example also explores
other callers. Its stage set is different. The dedicated recipe keeps
the original stock, normal, splice junctions, caller modes, HLA sets
and both ranking passes. The goal and baseline are in the
[speed plan](colo829-speed-plan.md). This is a research integration test.

## Verify the environment

Use Python 3.12, an editable Magnetar checkout and runplz 5.9.0,
matching the benchmark workers and CI. The driver uses a static cost guard.
GPU placement can wait up to 120 seconds for confirmed capacity shortages
across eligible zones. Probes return immediately on exhaustion. Jobs that
have already started are never resubmitted by this policy. Consumers can
fetch two files concurrently. They check the size and verified SHA-256
from runplz, hashing locally if the transfer lacks a verification record.
The optional shared quota database applies to generated drivers.
Run from the repository root. Supply a private output directory outside
the checkout. Build a [small local Docker image](local-smoke-tests.md)
with samtools, minimap2 and runplz 5.9.0 for the paired test.

```sh
python -m examples.colo829.benchmark fixture --directory "$directory" --image magnetar-smoke:local
```

This runs three isolated workers, streams reset reads to two mapping
partitions each, checks primary counts and indexes, publishes only
declared intermediate files and checks read identity and MM/ML tags
on a fourth worker. Save the resulting submission.json as the fixture
receipt. It tests the alignment and handoff path. It excludes the GPU
callers and reports.

## Overlap transfer and mapping

To test sequential input, add `--stream-reads` to the fixture and to
each subsequent invocation. Keep the fixture receipt for that mode.
The default still stages complete input files. Streaming opens at most
four 8 MiB ranges in parallel per input on a pinned generation, orders
the returned bytes and writes them to samtools reset with backpressure.
The BAM must have a CRC32C in its GCS metadata. The worker compares it
with a checksum computed over the entire stream before accepting output.
This mode adds google-crc32c 1.9.1 to the worker bundle. A local fixture
uses SHA-256. A transient transport error gets up to two retries of the
same range before any of its bytes are forwarded. Missing generations,
persistent read failures, truncation or a checksum
mismatch invalidate the stage. Restart from the beginning on failure.

The reference and GTF remain local files. Downstream random-access
consumers still require published alignments and their indexes. Streaming
changes the timing of input transfer. Record the mode when comparing
runs. The synthetic test validates read identity and tags. A real full
workflow is needed to measure any improvement.

## Plan without launching

Start from examples/pacbio_wgs_kinnex.yaml. Use the three v7 **aligned**
inputs from the COLO829 catalog. Use `bam` and `realign: true` for
each. Use the 2024 Q4 SPRQ pair and UW Kinnex FLNC, GRCh38 and GENCODE
v44. Set `--project`, `--subnet` and `--storage` explicitly. The project
needs private egress, OS Login/IAP access and a worker identity with
read access to the inputs and read/write access to the destination.
Planning verifies five nonempty object generations, three headers
and bucket locations. It writes jobs and offline placement plans.
Workers request a 1,000 GiB pd-ssd, private networking, no spot or
automatic workflow retries and provider-enforced deletion.

```sh
options=(--directory "$directory" --project "$project" --subnet "$subnet"
  --storage "gs://$bucket/benchmarks" --manifest "$manifest" --limit-usd 200
  --zone us-east1-b --accelerator A100)
python -m examples.colo829.benchmark plan "${options[@]}"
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

## Paid modes

`probe` starts a single GPU worker with a 25-minute deadline. It checks
GPU count, driver visibility, the Parabricks image, access to the pinned
inputs, and direct publication of a small receipt. `full` runs the complete
graph. Both modes require `--fixture-receipt`. The probe is a separate
billable submission. Choose the hardware only after verifying capacity.
The following commands are examples for an authorized benchmark budget.

```sh
python -m examples.colo829.benchmark probe "${options[@]}" --fixture-receipt "$receipt" --prior-usd "$prior"
python -m examples.colo829.benchmark full "${options[@]}" --fixture-receipt "$receipt" --prior-usd "$updated_prior"
magnetar status "$directory/$run_id" --watch --html
```

Three alignment workers run concurrently. Normal completion releases
DeepVariant. Both DNA alignments release single-process DeepSomatic across
chr1 through chrY. Joint HiPhase consumes the normal callset and both
BAMs. Severus consumes both haplotagged BAMs on the same worker. This
first implementation waits for Severus before ranking. RNA processing
uses name collation, oarfish genome projection and pbfusion, in parallel
with DNA processing. Coding ±25 and nearby phased germline ±10 kb
filtering precede concurrent Vaxrank passes on separate GPUs. The
[Parabricks 4.6 DeepSomatic reference](https://docs.nvidia.com/clara/parabricks/4.6.0/documentation/tooldocs/man_deepsomatic.html)
documents interval selection. Full run inputs are downloaded fresh.
Each worker records its versions and GPU workers sample usage.

The driver retains receipts and metrics. The benchmark audit checks
the Topiary peptide column for exact targets, and scans only protein
sequences in Isovar and amino acid windows in Vaxrank. Predicted effects
are counted separately. A sequence match cannot establish presentation.
See the [paired T4 measurements](colo829-rerun.md).

Inspect the individual destination
manifests for object names, versions, bytes and SHA-256. Only the three
alignment handoffs are temporary. A separate retained destination holds
diagnostics. After verification use [explicit cleanup](execution-and-storage.md#release-temporary-publications).
Compare counts, normalized calls, phasing, candidate order, peptides,
constructs and PDF to v7 before drawing a speed conclusion. Worker
timestamps use UTC and depend on synchronized clocks. Driver elapsed time
includes provisioning. The first input download split excludes initial
worker preparation and includes subsequent setup and publication.

### When faster capacity is unavailable

Ranking requests one device per HLA condition. The L4 and A100 plans use a
g2-standard-24 with two L4s and 96 GB RAM for this step. The T4 plan uses
an n1-highmem-32 with two T4s and 208 GB RAM. These sizes are specific to
the two COLO829 passes. Measure peak host memory and device use again if
the candidate set, model, or concurrency changes. See the
[GCE GPU configurations](https://cloud.google.com/compute/docs/gpus).

`--accelerator T4` selects four T4s on n1-highmem-64 for somatic calling
and four on n1-highmem-96 for germline calling. The somatic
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
All caller processes share the same container limit. The DeepVariant
planning budget is 128 GiB per concurrent process. DeepSomatic runs
as one process with a cap of 310 GiB or the available memory, whichever
is smaller. The 340 GiB A100 host therefore allows 276 GiB.

| Tool | Machine | GPUs | Processes × GPUs each | Container limit | Observed peak |
|---|---|---|---|---:|---:|
| DeepVariant | n1-highmem-96 | T4 | 4 × 1 | 560 GiB | 318.93 GiB |
| DeepVariant | g2-standard-96 | L4 | 2 × 4 | 320 GiB | Unknown |
| DeepSomatic | n1-highmem-64 | T4 | 1 × 4 | 310 GiB | 236.13 GiB |
| DeepSomatic | g2-standard-96 | L4 | 1 × 8 | 310 GiB | Unknown |
| DeepSomatic | a2-highgpu-4g | A100 | 1 × 4 | 276 GiB | Unknown |

The [December 19 measurements](colo829-rerun.md#second-run) apply to
these PacBio inputs and Parabricks 4.6.0-1. The plan reports
`prior_peak_gib` only for a measured image, stage, machine and partition
count. A null value means the combination still needs measurement.
`budget_gib` describes the planning allowance. It cannot predict peak RAM
on another sample.

For a lower-concurrency experiment add `--deepvariant-max-partitions 2`
to both `plan` and `full`. On four T4s this changes
[`--gpu-num-per-partition`](https://docs.nvidia.com/clara/parabricks/tool-reference/tools/deepvariant)
from one to two. The two processes still share the 560 GiB limit. This
preserves the GPU count, PacBio mode, read limits and reference. Measure
time and memory and compare all VCF records after headers before adopting
a new default. Neither memory savings nor speedup has been measured for
that configuration.

Check `caller-limits.json` for the configured limits and `caller-memory.jsonl`
for cgroup v2 samples taken every two seconds. Memory values are bytes.
The peak includes file cache. Compare anonymous memory and the OOM and
OOM kill counters before attributing a signal to memory pressure. The
worker prints the last observed sample to the log even on a caller error.
Samples may be unavailable on a different cgroup layout or after Docker
removes the container. An empty file means no observations.
