# Scheduling and storage across workers

## Validate before submission

`magnetar preflight --manifest case.yaml --strict` checks remote object
metadata and requires readable alignment headers. Default preflight reports
skipped checks separately. A successful metadata check establishes access
and a positive object size. It does not verify the complete file contents.
For a GCS BAM, the reader requests at most 4 MiB with gcloud before falling
back to samtools. Use `--allow-realign` only for a deliberate realignment.

A site profile can specify `max_cpus`, `max_gpus` and `max_memory_gb`
alongside `max_workers`. With an explicit GPU budget, ready GPU work
that fits goes first. Smaller CPU tasks can use remaining slots. Dispatch
and estimates count the declared resources of running shards and reserve
host memory for the largest configured retry (doubling per retry).
These are workflow-wide reservations. Leave headroom for runtime memory,
buffers, sorting and compression. The provider can allocate a larger
machine. The scheduler cannot enforce a process RSS or a VRAM ceiling. Set
`stage_resources` by stage ID to adjust the minima for the chosen tool
and site. For example, this fragment requests four A100s for one stage.

```yaml
max_workers: 6
max_gpus: 8
max_memory_gb: 1024
stage_resources:
  snv_pacbio_hifi_wgs:
    gpu: A100
    min_gpus: 4
    min_memory_gb: 280
```

Resource overrides affect placement. Confirm the executable actually
uses the requested devices. With runplz 5.4 the generated driver inspects
all placement plans before the first spawn. Offline planning does not
check live availability.

Once a fixture passes, append `--submit` to a fresh `workflow build`.
This can allocate paid workers. Use a new local output directory or
`--run-name`. Configure GCP project and zone, AWS region and key name,
or SSH host in the site profile as appropriate. `--worker-lifetime-seconds`
requests an enforced per-VM limit on GCP with a compatible runplz. Bound
the total separately. Submission runs strict preflight, rejects unbound
outputs and raw object-store paths, and requires a named `handoff_root`
for cross-worker files. Stage external data on a filesystem accessible
inside the selected containers first. Some generated plans, including
the [COLO829 example](archive/colo829-speed-plan.md), still lack fully bound commands.

Submission omits the two convergence placeholders from the worker DAG.
Use `--run-vaxrank` to finalize the collected `jobs/` directory on the
driver with Magnetar and Vaxrank installed. Add `--no-reconcile` to skip
consensus. Ensure the worker backend delivers the necessary VCFs and RNA
alignments to the driver. A publication receipt alone does not provide a
local copy. The driver event log covers worker execution. `submission.json`
records the subsequent submission outcome and elapsed time including any
requested ranking, excluding preflight. Completion requires three nonempty
result tables when ranking was requested. Validate benchmark contents and
published checksums separately.

## What works today

`magnetar run` renders the preset pipeline as one remote function or runs
it locally. `magnetar workflow build` writes a workflow spec and a Python
driver. Building alone launches no workers. The driver dispatches each stage as soon as
its dependencies succeed and a slot opens. A join waits for every shard of
each parent. Set `max_workers` in the site profile or pass `--max-workers`
to `workflow build` to limit concurrent calls (default 8). This limit counts
shards individually. Quotas and worker reuse are separate backend concerns.
The displayed waves describe the graph, without imposing runtime barriers.
After a failure the driver stops submitting work and waits for outstanding
calls. Each sibling still goes through its normal delivery checks before
the dashboard shows it as completed. Failed workflows preserve temporary
files for recovery. They never start a dependent job during this wait.

The [COLO829 benchmark](benchmarks.md) used custom
workers, so its allocation pattern does not describe the generated driver.

A reusable [runtime profile](dsl.md#decoupled-cluster--cloud-runtimeprofile-yaml)
already sets backend, location and storage preferences. For example, from
the repository root with a site-provided profile, build and inspect a plan.

```sh
magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --profile site.yaml --output ./plan
magnetar tools --workflow ./plan/workflow_spec.json
```

Here `--output` is a local directory for the spec and script. It does not
provision a bucket or configure a storage lifecycle.

For jobs submitted through runplz, use its [CLI](https://github.com/pirl-unc/runplz/tree/4e51750#cli-cheat-sheet)
with the output directory of the job you want to inspect.

```sh
runplz ps gcp
runplz status --outputs-dir ./out
runplz tail -f --outputs-dir ./out
```

Status is per job and depends on backend support. In runplz 5.3.0,
`runplz plan` inspects declared storage transfers for one function. It
cannot infer every file access inside a command. Machine selection varies by
backend. For example, [GCP selection](https://github.com/pirl-unc/runplz/blob/4e51750/runplz/backends/provisioning.py#L689-L724)
uses a catalog of eligible shapes.

The [runplz publisher](https://github.com/pirl-unc/runplz/blob/4e51750/runplz/storage/publication.py)
can isolate attempts, verify checksums and publish a manifest last. Magnetar's
`temp_outputs` cleanup operates on local paths after the last declared
consumer succeeds. It cannot reclaim published objects. A relative path on one
worker isn't automatically available to the next worker. A workflow needs
shared storage or a verified handoff. Magnetar's curated artifact filter is
separate from runplz output publication.

## Inspect resource and input requirements

```sh
magnetar tools --execution
magnetar tools --execution --workflow ./plan/workflow_spec.json --json
```

The catalog covers workflow images, typed stages and composite tools.
A profile describes the adapter's intended execution mode. The second
command shows the actual request, task count and CPU binding for each
stage. Review warnings for unused GPUs and commands with no explicit
device count. A site image can change tool behavior, so custom images
default to complete files. A resource request cannot prove utilization.

| Read access | What the scheduler can overlap |
|---|---|
| `sequential_reads` | A supported raw-read adapter can begin consuming a pipe during download. References and indexes remain separate. |
| `tee_first_pass` | A two-pass adapter may retain a complete first-pass copy for the second read. |
| `indexed_alignment` | Prepare the reference, environment and independent inputs while a closed alignment and its index arrive. |
| `complete_files` | Run independent producers in parallel. Wait for committed inputs before launching the command. |

These are input capabilities. A generated driver always verifies handoff
files before execution. By default it fetches up to two files concurrently
per worker, largest first. Set `handoff_concurrency: 1` in the site profile
for serial transfers. The worker's CPU allocation also caps this count.
Only complete, verified outputs can supply a downstream stage.

Generated commands can use `{cpus}`, `{gpus}` and `{mem_gb}` as well as
`MAGNETAR_CPUS`, `MAGNETAR_GPUS` and `MAGNETAR_MEMORY_GB`. CPUs are bounded
by worker affinity. The driver preserves device visibility and applies
native thread limits for OpenMP and Rayon. It defaults nested BLAS and
NumExpr pools to one thread. External executables can ignore these hints.
The streaming alignment templates divide the CPU budget between mapping,
upstream conversion and sorting. Pipeline processes still need at least
one thread each on a small worker. Receipts record the requested budget.
Measure actual CPU time, peak memory, GPU busy time and wall time to tune a site.

## Watch a driver or estimate a plan

```sh
magnetar status ./plan --watch --html
magnetar status ./plan --json
magnetar estimate ./plan --rates rates.json
```

The generated driver writes `events.jsonl` beside the script. Set
`MAGNETAR_RUN_DIR` if the driver is launched from a relocated copy.
Use one driver at a time per directory. Status replays the latest attempt.
Open `status.html` locally for the timeline. With `--watch` it refreshes
until completion or failure. Submitted time includes queueing. If the
driver disappears, check the last event time and verify worker status in
runplz. A missing terminal event leaves the last known state visible.
Only use de-identified names in stage IDs and run IDs.

For example, a hypothetical rate card for a site with one shared CPU
allocation and independently billed GPU calls could look like this.

```json
{
  "cpu": {"seconds": [120, 180], "hourly_usd": 2, "allocation": "host-a"},
  "gpu": {"seconds": 900, "hourly_usd": [10, 12]},
  "storage_usd": 0.5,
  "transfer_usd": 0
}
```

Supply representative seconds per shard, including expected startup or
retry time. Override defaults with `"stages": {"align": {"seconds": 600}}`
using stage IDs from the plan. A common allocation name charges the entire
interval from first submission through last completion once, including
idle gaps. It assumes enough capacity to run the scheduled calls. The
critical path assumes unlimited concurrency. The wall time simulation
obeys the plan's worker limit. The two endpoint scenarios are estimates,
not guaranteed bounds. Unknown durations or charges suppress a total.
Storage and transfer are whole-run amounts. No provider APIs are queried.

### Share GCE quota on one driver host

For concurrent experiments, set one field in the GCP site profile on each
cooperating driver. Choose the same absolute path in an existing private
directory on a local disk. For example, a site might use the following
settings and declare the boot disk size for every stage.

```yaml
backend: gcp
gcp_project: example
gcp_zone: us-east1-b
gcp_boot_disk_type: pd-ssd
gcp_quota_db: /srv/magnetar/private/pending.sqlite
```

The generated driver uses [runplz 5.7 reservations](https://github.com/pirl-unc/runplz/blob/v5.7.0/docs/planning.md#share-claims-across-local-drivers).
Only dispatch reads project and regional quotas through gcloud. Build and
estimate stay offline with respect to quota. Omit the database setting to
disable the check. Each worker needs one unambiguous placement with
deletion on finish. Retries that can change placement, detached workers
and worker pools are incompatible with this mode.

Each shard must claim the planned allocation before launch. If quota runs
out, other ready tasks can proceed. Status shows `quota_wait`. When no
jobs are active the driver waits up to `gcp_quota_wait_seconds` (default
300, zero for immediate failure). A missing quota metric, stale observation
or missing read access stops submission. GCP can still run out of capacity.
A fresh observation can include an active reservation twice. This can
delay launches until a worker finishes. Estimates exclude quota waits.

Successful returns and rejected submissions release their claims. An
interrupted driver or uncertain remote failure leaves the claim in the
database. Inspect `runplz.quota.Reservations(path).pending()` locally.
Check the other drivers and provider before calling `release(token)` on
an abandoned claim. A token has no time-based expiry. Keep this database
off shared filesystems and object storage. Drivers on different hosts
need a separate coordinator.

### Use the runplz price snapshot

With [runplz 5.7 offline prices](https://github.com/pirl-unc/runplz/blob/v5.7.0/runplz/prices.py)
installed, a GCP site can specify the project, zone and boot disk type.
Set the boot size per stage using `min_disk_gb`. These settings affect
both the generated driver and estimates. For example, the following
profile selects a four-A100 worker for one named stage.

```json
{
  "backend": "gcp", "gcp_project": "example", "gcp_zone": "us-east1-b",
  "gcp_boot_disk_type": "pd-ssd",
  "stage_resources": {
    "snv_pacbio_hifi_wgs": {"gpu": "A100", "min_gpus": 4, "min_disk_gb": 1000}
  }
}
```

Pass a timings file such as `{"gpu":{"seconds":[1200,1440]}}` with
`--rates`. The JSON result includes the price date, source links, machine, hourly
components, billable seconds and estimated dollars per call in
`runplz_per_call`. Each scatter shard incurs the billing minimum.
These prices assume a single successful allocation per call, with setup
and teardown included in the duration. Use explicit hourly rates for
shared allocations, retries on different hardware, unpriced regions and
ambiguous placements. A supplied hourly rate takes precedence. Missing
disk rates or sizes leave compute cost unknown. Supply whole-run storage
and transfer estimates separately for a total. The built-in rates cover
selected on-demand Linux machines in `us-east1`. Use site rates for separately attached cards such as the T4. They are a dated planning
aid. Check current rates before spending.

## Sortable run directories

`--run-name` gives each plan a dated directory directly under the chosen
output root. Use a short description of the change you are testing. Named
runs include the sample ID from the plan or the patient ID for a workflow.
Use de-identified IDs. The default placeholder `patient` is omitted.

```sh
magnetar run --manifest examples/illumina_wes_rna.yaml --run-name "Baseline v7" --output ./results --dry-run
magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --run-name "Baseline v7" --output ./plans
```

For example, `2026-12-18-16h16m46s-baseline-v7-COLO829-f4a86d901b` sorts by UTC
plan creation time to the second. The path uses a custom clock format.
The matching `run_created_at` value is `2026-12-18T16:16:46Z` in
[RFC 3339](https://www.rfc-editor.org/rfc/rfc3339.html#section-5.6).
The description is normalized to up to 40 lowercase
ASCII letters, digits and hyphens. The sample or patient ID keeps its
case and uses up to 48 characters. Punctuation becomes hyphens in the
path. Look up the original identifier in the metadata. A random 10-digit
hexadecimal suffix distinguishes runs created in the same second. The suffix is independent of cache identity.

Each new invocation with `--run-name` creates a new ID. Reuse the generated
script and staging directory to resume a run with its original ID. Without
this option, `--output` keeps its existing meaning. For a cloud destination,
`magnetar run` appends the ID to the remote output and local staging roots.
For `workflow build`, the directory holds the local spec and driver.
Both commands include the ID in `--json` output for named runs.
Python callers can use `run_name=` on `build_plan` or
`compile_manifest_to_workflow`, or call `magnetar.new_run_id(description, sample=sample)`.

## Pass a file between isolated workers

For a named workflow with explicit file dependencies, add one optional
site profile field, for example `handoff_root: gs://magnetar-scratch`.
A shared absolute filesystem path or an S3 prefix also works with the
corresponding runplz provider. Use a trusted root in the worker region.
Verify the region, access controls and worker credentials before launch.
The compiler cannot infer them from a bucket name.

A producer declares a relative file in `outputs`. A consumer lists the
producer in `depends_on` and the same filename in `inputs` or `file_lists`.
The driver asks runplz to publish the producer's declared files under
`runs/<run-id>/work/<stage>/`, with runplz attempt isolation beneath it.
A committed receipt must cover each declared output. Consumers stage
only the matching files and declared companion indexes on their own
workers, then verify size and SHA-256. The driver passes references.
A missing or failed delivery blocks the child. An integrity failure
stops the consumer before its tool runs.

This opt-in mode requires a local plan directory. It covers explicit file
edges. External source staging, directory scans, aggregate assembly and
final delivery still need site-specific bindings. A producer's extra
declared outputs stay in its publication. Copy retained results to the
durable root before releasing scratch. No remote expiration or deletion
is performed. Runplz owns transfer and publication. Magnetar maps the
workflow's file dependencies to publication receipts.

## Worker scratch and reuse on a filesystem

Put an absolute worker-visible path in the site profile, or pass
`--scratch-root /shared/project-scratch` to `workflow build`. Workers must
already have access to that directory. For example, a site can explicitly
allow one reviewed stage to publish and consume shared entries.

```yaml
scratch_root: /shared/project-scratch
shared_cache_stages: [align_dna]
```

Use one trusted sharing group per root. The allowlist is an assertion that
the stage is deterministic and declares every file, reference, parameter
and code dependency. Do not list a stage that depends on undeclared files,
environment overrides or mutable services. Use the exact stage ID from the
spec. A named run, a SHA-256 image digest and a regular file input named
`reference` or `ref` are required. Unverified URIs, missing inputs and directory
outputs skip shared reuse. The default image tags cannot populate this cache.

Generated workers hash declared local inputs and outputs, including indexes
received from upstream workers. They use the logical file names in the
cache key so a new temporary directory does not affect reuse. This adds read
I/O. Restarts check the run, logical command, stage settings, code and
checksums. Within one run a mutable image tag is assumed stable. Use
`MAGNETAR_FORCE=1` on workers to bypass reuse. Shared hits copy verified
files into the destination and record `source_run_id`. Publication uses
private staging and an atomic directory rename. The filesystem must
support these semantics. A failed publication leaves the run output intact.

Work and small status records live under `runs/<run-id>/{work,debug}/`
by stage, shard and unique attempt. Unnamed attempts use `unnamed`.
Successful attempts release their temporary work. Failed ones remain for
recovery. The worker leaves shared entries and diagnostics for the site's
retention policy. This feature does not mount storage, relay outputs
between isolated workers, or delete remote objects. Remote publication
and cleanup follow [runplz #290](https://github.com/pirl-unc/runplz/issues/290).

## Proposed storage layout

Use two roots in the same region, one for retained results and one for
disposable scratch. Both can be bucket prefixes or filesystem paths.
Prefer separate buckets when deletion protection or access policies differ.
Keep worker-local files on local scratch until a handoff is required.

```text
gs://magnetar-outputs/<run-id>/
    manifest.json
    outputs/
    metrics.json
    report.html

gs://magnetar-scratch/
    runs/<run-id>/
        work/<stage>/<attempt>/
        debug/<stage>/<attempt>/
    cache/<stage>/<content-hash>/
```

The same run ID locates the results and both kinds of temporary data.
The scratch root groups run-specific files under `runs/` so a run listing
never needs to traverse the cache. A stage is a named workflow step, such
as `align_pacbio_hifi_wgs`. Its path label would be `align-pacbio-hifi-wgs`.
The tool, image, parameters, dependencies and resources belong in the
stage specification. The stage ID stays stable when a different tool
performs the same operation. A split stage can add a shard before the
attempt, as in `snv-illumina-wes/chr17/attempt-2/`.

Store a checkpoint by extending
the lifetime of a work artifact in place. Keep reusable cache objects outside
any individual run. Within a single access boundary, many runs can reference
one cached artifact. Deleting a run's temporary data must leave shared cache
objects and retained results intact.

| Class | Suggested starting policy |
| --- | --- |
| Worker scratch | Remove after verified handoff or last local use. |
| Work | Release after all consumers succeed, with 24 hours of recovery time. |
| Checkpoint | Keep expensive restart points for 3 days after termination. |
| Diagnostics | Keep redacted logs, checksums and metrics for 7 days. Allow a time-limited hold for selected failure artifacts. |
| Shared cache | Evict unused entries after 30 days or as needed for the space budget. Protect active references. |
| Results | Retain approved deliverables and provenance under project policy. Exclude from temporary cleanup. |

[GCS lifecycle prefixes](https://docs.cloud.google.com/storage/docs/lifecycle)
cannot match a wildcard like `*/debug/`. With this layout, run-aware cleanup
must track when each artifact becomes disposable. If separate native prefix
rules are the priority, put `work/` and `debug/` above the run ID on that site.
Keep the same logical storage classes in either case.

The site supplies its allowed locations, credentials by reference, shared
roots, rate card and retention defaults once. The workflow declares
dependencies, resource requirements and which outputs are temporary,
resumable or final. Allow a per-run debugging override.

These windows are examples. Inputs and reference caches have independent
owners. Never register them for run cleanup. Apply the same access controls
to intermediates as to inputs. Paths, logs and arguments can contain sensitive
information.

### Place the compute before copying data

1. Prefer workers near the largest verified input replica. Use a shared
   filesystem when both workers have access. Co-locate a producer and its
   consumer when transferring their large intermediate costs more than
   keeping a suitable worker. Favor the same zone for direct VM transfers.
2. For a remote handoff, publish once near the workers. Share an immutable
   reference with consumers. Each reads only the required files directly.
   Count every read when estimating transfer costs. Require explicit opt-in
   for a different region, provider or relay through the submitting machine.
3. Write each attempt to a fresh location. Verify size and checksum, then
   commit the manifest last. Consumers use the winning manifest and check
   that its outputs still exist. Record exact object versions, upstream
   digests, tool and image identity, options and time. Never select a result
   by listing a prefix and guessing which attempt is newest.

### Reclaim space safely

Start the grace period when the last consumer releases an object. Preserve
active readers, retries, holds and the last recoverable copy of required
outputs. Preview the exact object versions and bytes, then conditionally
delete only those versions. Be conservative where conditional deletion is
unavailable. Keep the small audit record after deleting payloads.

Use prefix lifecycle rules as a backstop for abandoned attempts. Age rules
can start at upload, long before a run finishes. Keep active or held data
outside expiring prefixes or give it a sufficiently long protected lifetime.
[GCS soft delete and versioning](https://docs.cloud.google.com/storage/docs/lifecycle)
can retain deleted data. [S3 lifecycle](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)
needs separate handling for noncurrent versions and unfinished multipart uploads.

### Plan and monitor from the same records

Dispatch a stage as soon as its own inputs are committed and its resource
limits permit it. Track time waiting for inputs separately from queue,
provisioning, compute, upload and idle time. Estimate elapsed time along
the longest dependent path subject to resource limits. Estimate dollars
from each allocation's billable window, plus storage and transfers. Include
startup and retries, count a shared allocation once and mark unknown costs
explicitly. Show the same events in a CLI and a read-only timeline.

## Prior art and open work

See the [OpenVax cloud genomics reading guide](https://www.openvax.org/openvax/cloud-genomics/)
for an annotated comparison of cohort scheduling, reuse, cost planning and
release testing.

- [Nextflow profiles and labels](https://docs.seqera.io/nextflow/config)
  centralize site-specific settings. [Local scratch](https://docs.seqera.io/nextflow/reference/process/directives/scratch)
  keeps task files close to the worker. Its [resume checks](https://docs.seqera.io/nextflow/cache-and-resume)
  require both a matching task and surviving outputs.
- [Snakemake profiles](https://snakemake.readthedocs.io/en/stable/executing/cli.html#profiles)
  separate system and workflow defaults. Its [temporary files and grouping](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#protected-and-temporary-files)
  let dependent jobs share a node.
- [Prefect work pools](https://www.prefect.io/docs/v3/concepts/work-pools)
  supply shared infrastructure defaults and concurrency controls.

The runplz issues cover [locality and byte accounting](https://github.com/pirl-unc/runplz/issues/289),
[expiry and holds](https://github.com/pirl-unc/runplz/issues/290),
[price estimates](https://github.com/pirl-unc/runplz/issues/291),
[grouped status](https://github.com/pirl-unc/runplz/issues/292) and
[bounded worker reuse](https://github.com/pirl-unc/runplz/issues/293).
Track [failed required uploads on detached GCP workers](https://github.com/pirl-unc/runplz/issues/287)
before depending on automatic teardown to preserve the only copy.

## Release temporary publications

An opt-in site profile can set `handoff_grace_seconds` alongside `handoff_root`.
For example, 86400 gives a one-day recovery window starting after the last
successful delivery, including host ranking. By default all publications
are retained. A stage's ordinary publication can expire only when its
entire declared output set appears in `temp_outputs`. Mixed and final
outputs stay retained. The [COLO829 driver](colo829-recipe.md#overlap-ranking-with-severus)
also tracks a separate temporary checkpoint. Its receipt must cover exactly
the files the consumer needs from that stage, under a dedicated scratch
prefix for this run. The same holds and completion checks apply. This requires [runplz 5.6 or newer](https://github.com/pirl-unc/runplz/blob/main/docs/reuse-and-retention.md)
on driver and worker.

Use a trusted, private directory per named `workflow build --submit` invocation.
A successful driver records receipts in `handoffs.json`. The CLI requires
matching driver and submission records and a completed consumer graph.
An interrupted job, failed delivery or manual driver invocation cannot
release work. This covers readers in the compiled DAG only. A publisher
with consumers outside the run should leave retention enabled. Serialize
administrative holds and cleanup with any external readers.

```sh
magnetar cleanup "$directory"
magnetar cleanup "$directory" --hold align_normal_pacbio_hifi_wgs
magnetar cleanup "$directory" --confirm "$run_id"
```

The first two calls preview eligibility. Create `HOLD` in the directory
to protect the whole run or `HOLD-<stage_id>` to protect one producer.
A `--hold` flag only applies to that invocation. The last command asks
runplz to verify ownership, the committed manifest and exact object
versions again. It never deletes by prefix. Generation changes, unknown
providers or unsupported conditional deletion block removal. Soft delete
and storage retention policies can continue billing after removal.

## Inspect scheduling decisions

Use `magnetar status DIRECTORY --watch --html` during execution. The command
refreshes the terminal and writes `status.html` in the run directory.
Select a stage in the timeline to filter the decision history. Select
**All stages** to restore it. The URL fragment records that choice.
The bars show elapsed time from submission, including placement waits
and delivery. They do not estimate percentage complete.

Use `magnetar status DIRECTORY --stage somatic --watch` to follow one
stage in a terminal. The overall state and clock still cover the whole
run. Use `magnetar status DIRECTORY --json` for structured replay after
a run. A stage filter also applies to JSON and the generated HTML.
The append-only `decisions.jsonl` retains past invocations. By default the
views use the latest invocation and ignore unfinished records.

To investigate a placement or idle period, choose a time with a UTC suffix
or explicit offset. These commands also work after a retry.

```sh
magnetar status DIRECTORY --at 2026-12-20T15:44:00Z --html
magnetar status DIRECTORY --at 2026-12-20T15:44:00Z --stage germline --json
```

The replay stops the dispatch clock at that time or the end of that
invocation, whichever came first. It includes decisions up to and including
the timestamp. Worker records arriving later can fill gaps at their original
event times. Replay reflects the recorded events and depends on clock
synchronization. It ignores the mutable submission summary, so later host
collection and ranking outside dispatch are excluded. The snapshot goes to
`status-at.html` and leaves the live `status.html` alone.

Read the decision and reason together. A stage might wait for a dependency,
a worker slot, quota or CPU, GPU or RAM headroom. Admission records the
remaining chain depth, bypass count and other ready stages. A backfill
uses resources that the current preferred stage cannot use yet. A verified
early checkpoint can release a consumer before its producer finishes.

Worker task events explain how a single machine assigns CPU, RAM,
transfer slots, scratch space and individual GPUs. A device index of
zero means the first GPU. Requests describe reserved resources. Utilization requires
separate samples. The COLO829 example returns worker events with verified results.
Providers with live events can use `worker_decision` to project the same
fields into the trace while work is active. Replay sorts by event time
so a delayed delivery appears at its original timestamp.

The optional GPU pool records quota decisions, confirmed stockouts and
requeueing. An admitted request is distinct from a provider-confirmed
allocation. Drivers can also record candidate zones, purchase model,
projected read bytes and cost, and actual placement times. Missing fields
mean the driver did not report them. The trace excludes worker arguments,
raw storage URIs, credentials and provider error text.

## Compare data movement across sites

`magnetar.locality` compares already compatible runplz candidate groups
offline. A site identifies a provider and region. Supply a zone for
zonal storage, including worker disks. Model every read and return write
separately. A regional bucket in the worker region is local. Cross-zone,
cross-region and cross-provider flows require an approved directional
rate, an authorized destination and explicit byte and cost bounds.
A known zero rate can tie a local option. Paid options sort by cost,
then transferred bytes. Compute preference breaks ties. Any disallowed
zone excludes its entire group because runplz can try fallback zones.

The COLO829 driver uses this policy with live GCE quota checks. It only
considers machines it can configure, validate, budget and delete. Other
providers can be compared from supplied plans and prices. Automatic
cross-provider discovery and execution still need runplz support for
[inventory and allocation events](https://github.com/pirl-unc/runplz/issues/316)
and [network readiness](https://github.com/pirl-unc/runplz/issues/318).

With [runplz 5.10](https://github.com/pirl-unc/runplz/pull/317), the driver
samples the redacted event history on active futures. Requests, pending
allocations, refusals, allocations and teardown appear as separate entries.
When available, the view shows the shard ordinal, job attempt, placement
attempt, zone, queue deadline and actual elapsed seconds from the request.
A last read on success or failure includes events between polls, even for
siblings finishing after another job failed. An unavailable observer can
leave gaps. Use the provider console to resolve uncertain teardown.

### Interpret a verified handoff

After a worker returns successfully, its receipt adds a **worker inputs
verified** entry at the original verification time. This covers declared
intermediate files fetched from other stages. It excludes independent
source reads, streamed inputs and output publication.

* **Verified bytes** counts the materialized files once. Effective MiB/s
  divides that total by wall time from the first fetch through the last
  integrity check. Concurrent downloads share one clock.
* **Bytes transferred** and **retries** use runplz counters where every
  file has a reading. Transfer bytes can exceed verified bytes. A missing
  counter stays unknown. Use provider billing records for actual egress.
* **Transfer slots** is the maximum number of concurrent files. **Peak
  requests per file** is the largest request concurrency reported for a
  single file. A large file can use multiple parallel ranges.

These counters omit paths and object names. A failed checksum stops the
consumer before execution and cannot produce a successful transfer event.

## Compare approved sites

Install the optional `magnetar[runplz]` extra. Save the sites you want
to check in `sites.json`. Replace the sample account identifiers and
use the appropriate CLI credentials for each account.

```json
[
  {
    "scope": {"provider": "gcp", "account": "example", "region": "us-central1",
              "zones": ["us-central1-a", "us-central1-b"]},
    "machines": ["a3-highgpu-2g"],
    "provisioning": "flex_start",
    "worker_lifetime_seconds": 12600
  },
  {
    "scope": {"provider": "aws", "account": "123456789012",
              "region": "us-east-1", "zones": ["us-east-1a"]},
    "machines": ["g5.12xlarge"],
    "provisioning": "spot"
  }
]
```

```sh
magnetar inventory sites.json > inventory.json
```

This command explicitly reads the named catalogs with runplz. It reserves
nothing and moves no data. Treat the report as private since it identifies
cloud accounts. Inspect `status`, `observed_at` and `ttl_seconds` on both
the catalog and any individual forecast. An unavailable or partial result
can omit machines. An empty attachment list can also mean incomplete device
coverage. Check [runplz #320](https://github.com/pirl-unc/runplz/issues/320)
for N1 highmem. The CLI omits N1 forecasts without an exact attachment.

GCE Flex-start reports a wait category. GCE Spot reports obtainability
and estimated uptime. EC2 Spot uses placement scores. None promises a
start time. On-demand requests have no forecast. The AWS integration here
is read-only. The [COLO829 recipe](colo829-recipe.md#choose-an-available-gpu)
uses GCE for live automatic placement. It limits zone changes to a single
approved job and compares the rebound plan against the original before
submission. It never changes cloud accounts or buys a different class of
service in response to an inventory result.

### Compare the stages in a workflow

To check compatibility against a generated workflow, use a site policy
in place of the bare list of sites.

```sh
magnetar inventory policy.json --workflow ./plan > matches.json
```

For local matches only, set `home` and `sites`. The site describes where
the stage data resides. Use `provider/region` for regional storage and
`provider/region/zone` for a zonal disk or scratch location. A remote
worker requires an explicit policy for that stage. For example, this
illustrative policy compares the same two-H100 profile in two zones.
It allows up to 120 GiB in and 10 GiB back at caller-supplied rates.

```json
{
  "home": "gcp/us-east1",
  "sites": [
    {
      "scope": {"provider": "gcp", "account": "example", "region": "us-central1",
                "zones": ["us-central1-a", "us-central1-b"]},
      "machines": ["a3-highgpu-2g"],
      "provisioning": "flex_start",
      "worker_lifetime_seconds": 12600
    }
  ],
  "stages": {
    "somatic": {
      "flows": [
        {"direction": "read", "size": 128849018880},
        {"direction": "write", "size": 10737418240}
      ],
      "routes": [
        {"source": "gcp/us-east1", "destination": "gcp/us-central1", "usd_per_gib": 0.02},
        {"source": "gcp/us-central1", "destination": "gcp/us-east1", "usd_per_gib": 0.02}
      ],
      "max_bytes": 139586437120,
      "max_usd": 2.60
    }
  }
}
```

Add `storage` to a flow when its location differs from `home`. Include all
input and output locations. Sizes are in bytes. Use the applicable total
directional rates including network, NAT and retrieval charges. Explicit
zero means a confirmed free route. Unknown or overlapping prices block
a remote match. A missing direction requires an explicit zero-byte bound.

Each stage lists matches in order of transfer cost and chargeable bytes,
with reasons for exclusions. This is a hardware and data movement check.
It uses the declared stage profile, including CPU, host RAM, GPU count,
model, per-device VRAM and any pinned shape or compute region. For the
automatic benchmark the declared shape represents the primary profile.
Inspect each compiled alternative separately. Unknown GPU attachments
remain unverified. Provisionable disk space, driver compatibility, quota,
actual capacity and compute charges still need checking. A saved report
records what the catalog showed at the time of the query. Running the
command again obtains a new observation and leaves the workflow unchanged.
