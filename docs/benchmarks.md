# Living Technical Report & Benchmarks: COLO829 End-to-End Speed and Multi-Modality Accuracy

> **Living Technical Report — `magnetar v0.3.33` (updated 2027-01-01)**
>
> **Engineering target:** Process paired tumor/normal PacBio HiFi WGS (~41x/42x) plus tumor PacBio Kinnex RNA (~17M FLNC reads) from cloud object storage (`gs://`, `s3://`, `r2://`) through verified germline/somatic SNV/indel/SV calling, RNA quantification, holistic QC, and `isovar` / `topiary` / `vaxrank` vaccine ranking in **under 60 minutes on GPU**, publishing only curated artifacts.

**January 1, 2027.** The fastest cold run was **r30**. Its report was ready
**45m 16s** after the first read fetch. Verified delivery took **52m 19s**
from workflow submission. The estimated cost was **$30.28**. All five
previously measured DIA-MS peptides matched their expected source and
restricted allele. [Download the sanitized timing data](benchmarks/colo829_timings.json).

## Full COLO829 run history

All 15 completed whole-genome attempts are shown, including runs recovered
after a retry. Each GPU column counts devices allocated across stages,
not peak concurrency. G4 denotes RTX PRO 6000 Blackwell. The first
four rows used a different workflow. Times use hours, minutes and
seconds. A dash means the same measurement was unavailable.

| Run | VMs | Calling GPUs | Rank GPUs | Reads → report | Submit → verified | Est. USD | DIA-MS | Main observation |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| v7 | 3 | 8 T4 shared | shared | 6:12:14 | - | 97.61 | 3/5 | DeepSomatic retried after a failed partitioned attempt |
| T4 #1 | 7 | 8 T4 | 2 T4 | ~4:41 | 4:44:40 | 56.11 | 3/5 | Managed workers, separate fusion correction |
| T4 #2 | 7 | 8 T4 | 2 T4 | ~4:38 | - | 54.04 | - | Streamed inputs, DeepVariant retry |
| H100 trial | 9 | 2 H100 + 4 T4 | 2 T4 twice | ~4:08 | 4:09:51 | 61.04 | 3/5 | Faster DeepSomatic, one rank retry |
| r16 | 10 | 12 H100 | 1 H100 | ~1:54 | 2:07:02 | 49.56 | 3/5 | Six shards, capacity delay before ranking |
| r21 | 10 | 10 H100 + 1 G4 | 1 H100 | ~1:21 | 1:31:18 | 40.61 | 5/5 | Phasing overlapped calling, both CDKN2A frames recovered |
| r22 | 10 | 10 H100 | 1 H100 | ~1:29 | 1:33:23 | 35.60 | 5/5 | Smaller CRAM handoff, longer queue |
| r23 | 10 | 12 G4 | 1 G4 | 1:03:16 | 1:07:20 | 26.63 | 5/5 | Lowest estimated cost |
| r24 | 10 | 11 G4 | 1 G4 | 1:01:28 | 1:04:40 | 33.53 | 5/5 | Faster Vaxrank, stalled prewarm |
| r26 | 10 | 11 H100 | 1 G4 | 1:16:26 | 1:20:44 | 38.42 | 5/5 | A single-GPU replacement delayed calling |
| r27b | 10 | 4 G4 + 8 H100 | 1 G4 | 1:02:13 | 1:08:02 | 39.72 | 5/5 | Mixed GPU placements, warm ranker |
| r28 | 10 | 12 G4 | 1 G4 | 0:54:38 | 0:58:33 | 29.42 | 5/5 | First report under one hour |
| r29 | 10 | 12 H100 | 1 H100 | 1:08:25 | 1:13:21 | 42.07 | 5/5 | H100 fallback after G4 shortage |
| **r30** | **11** | **10 G4** | **1 G4** | **0:45:16** | **0:52:19** | **30.28** | **5/5** | Two DNA workers per sample, five callers |
| r31 | 14 | 12 G4 | 1 L4 | 1:00:01 | 1:04:25 | 31.57 | 5/5 | Longer wait and a 32-vCPU rank worker |

Times prefixed by ~ are approximate hours and minutes from the earlier
benchmark summary. For v7 the report endpoint is the ranked CSV. Its
three tables were verified **6:21:25 after first fetch**. The archived
[T4 runs](archive/colo829-rerun.md) took 4:42:06 and 4:37:58 from fetch
to delivery. They used seven principal stages, with separate attempts
and probes included in the cost where documented. T4 #2 matched all
209 ranked windows, but the archive gives no independent exact-peptide
audit. The [H100 trial](archive/colo829-h100.md) counted both ranking
attempts and recorded three matches in ranked windows. Earlier peptide
checks used different output columns from the later source and allele
checks. Early estimates cover different billing windows. Only r28–r31
share the cost calculation below. These are estimates, not invoices.

The failed whole-genome attempts are also retained in the
[timing records](benchmarks/colo829_timings.json). r13 failed during
ranking at 2:16:04, r14 lost a caller at 0:55:35, r25b failed in Isovar
and r27 failed to provision the callers. The chromosome 20 smoke test
covers a subset and has no full-genome time.

### Worker qualification in v0.3.33

[The COLO829 validation and performance plan](colo829-qualification.md)
sets out the checks required before interpreting new timing results.
Fresh and refreshed images share the Python package list, annotation
builder and provenance checks. Refresh preserves the original reference
size and generation for unchanged files. The candidate pins Vaxrank
4.13.2, Topiary 6.74.1, Flyby 0.2.37 and Parakeet 2.7.0. The most
recent measured run remains r31.

### Candidate worker changes in v0.3.32

The refreshed image pins Vaxrank 4.13.1, Isovar 2.47.1 and runplz
5.35.1. Full non-legacy launches report newer releases before provisioning.
The worker verifies the installed Python versions against the selected
pins. An explicit G4 request in the ultra profile now covers ranking
and calling across the approved regions. Automatic placement still
allows other GPU families. These changes have no measured COLO829 timing yet.

The optional RNA path saves the initial primary FASTQ locally during
CPU alignment. It strips alignment tag comments only on the quantification
copy and preserves the input to minimap2. It uses one indexed
[oarfish pass](https://github.com/COMBINE-lab/oarfish) over the sample.
This changes the order from coordinate order to input order. Check
expression, fusion support and ranks on matched inputs before adoption.
SV recovery and germline archiving now start once phased and somatic
calls are gathered, overlapping the separate coding filter. The final
ranking stage still waits for its evidence.

## Cold runs with dynamic worker counts

All times are elapsed minutes and seconds. Each run used one RNA worker.
The DNA column counts workers **per sample**, with separate normal and
tumor inputs. All alignment workers had 224 vCPUs. Machine labels give
the GPU family and host vCPU count. Totals exclude the controller.

| Run | VMs | DNA | Calling VMs, rank VM | DNA time | Calling | RNA wait | Rank wait | Rank work | Reads → report | Submit → verified |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r28 | 10 | 1 | 6 × G4-96, G4-48 | 23:16 | 11:48 | 0:00 | 4:30 | 15:03 | 54:38 | 58:33 |
| r29 | 10 | 1 | 6 × H100-52, H100-26 | 23:34 | 28:25 | 0:00 | 1:48 | 14:38 | 68:25 | 73:21 |
| r30 | 11 | 2 | 5 × G4-96, G4-48 | 16:05 | 12:14 | 2:35 | 2:53 | 11:29 | 45:16 | 52:19 |
| r31 | 14 | 3 | 6 × G4-96, L4-32 | 12:37 | 15:15 | 3:03 | 5:52 | 23:14 | 60:01 | 64:25 |

The first five time columns sum to reads-to-report time before rounding.
Calling includes the gap from DNA completion to the last caller starting,
plus that caller's work. RNA wait counts only RNA work that continued past
calling. Rank wait includes publication and startup after both paths
finished. Rank work includes transfer and runs through the end of Vaxrank.
Submission starts the workflow clock after controller setup and preflight.
From controller startup through delivery, r30 took 55m 25s and r31 took
68m 18s. Run r28 uses the retained step timestamp here, about two seconds earlier
than its original summary.

* **r30** used v0.3.29 in balanced mode. It reused all six prewarmed GPU
  workers. DNA time fell by 7m 12s relative to r28. RNA finished 2m 35s
  after the callers. PDF rendering and the software versions also changed
  since r28, so the full difference cannot be attributed to CPU count.
* **r31** used v0.3.30 with the speed objective and per-chromosome CRAM
  output. It published 144 files for 24 chromosomes across six DNA
  workers before requesting GPUs. Three zones rejected the planned
  48-vCPU L4 rank worker over 131 seconds. A 32-vCPU L4 worker ran the
  job. The report missed the one-hour target by 0.95 seconds. Neither run
  used the changes introduced in v0.3.31.

Relative to r30, r31 saved 3m 27s on DNA. Calling took 3m 01s longer,
largely because the last caller started later. Waiting for RNA cost an
additional 27s and the rank worker started 2m 59s later relative to input
completion. Ranking itself took 11m 45s longer. Vaxrank increased from
529s to 1,112s and SV gathering from 85s to 213s. The batched MHC step
within Vaxrank took 20.5s and 39.9s. These are two observations with
different host machines, scheduling strategies and chromosome groups.

### Estimated cost in US dollars

| Run | DNA | RNA | Calling | Rank | Controller | Transfer | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r28 | $8.48 | $5.59 | $12.39 | $1.74 | $0.16 | $1.07 | $29.42 |
| r29 | $8.60 | $5.39 | $24.45 | $2.37 | $0.20 | $1.07 | $42.07 |
| r30 | $12.14 | $5.54 | $10.28 | $1.11 | $0.15 | $1.07 | $30.28 |
| r31 | $14.51 | $5.56 | $9.53 | $1.05 | $0.18 | $0.72 | $31.57 |

The estimates use [catalog rates](../magnetar/cloud.py) from worker
startup through deletion, $0.24 per worker-hour for disk and $0.1573 per
controller-hour. For r28 and r29 the insert completion time approximates
worker startup. Remote transfer uses $0.02 per GiB of verified inputs
and published outputs for each worker outside the storage region. This
counts both crossings when one remote worker publishes data and another
retrieves it. The original r28 and r29 estimates of $31.03 and $41.75
remain in the historical records. All figures are estimates. Totals
use unrounded components.

### Callsets and DIA-MS controls

| Run | Small calls | Shared with r29 | SV records | Shared with r29 | Windows at the same rank | DIA-MS matches | RNA assembled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r28 | 42,426 | 42,426 | 163 | 163 | 181 | 5/5 | 3/5 |
| r29 | 42,426 | 42,426 | 163 | 163 | 181 | 5/5 | 3/5 |
| r30 | 42,428 | 42,412 | 163 | 153 | 181 | 5/5 | 3/5 |
| r31 | 42,427 | 42,414 | 160 | 147 | 181 | 5/5 | 3/5 |

Small calls match by chromosome, position, reference and alternate
allele. Structural variant (SV) records also match end, length and
orientation where present. Windows match by source identifier, amino
acid sequence and source rank. The two new runs independently accounted
for 9,151,893 normal and 8,123,376 tumor primary reads. Unmapped and
noncanonical reads are recorded separately in the timing data.

Across all four runs, 849 of 1,003 exact SMaHT DAC small variants
matched. The [SV benchmark](../magnetar/translocation_recovery.py)
matched 47 of 54 SMaHT events in r28 through r30. In r31 it matched
the same 47 plus a chromosome 15 inversion at 23,440,460–23,461,733
represented by breakends in the callset. All four runs matched the
same 46 of 68 Valle-Inclán events. Interchromosomal matches were
4 of 4 for SMaHT and 5 of 13 for Valle-Inclán. The evaluator matches
events one to one using SV type, orientation, a 500 bp breakpoint
tolerance and a minimum size ratio of 0.5. The public reference sets
cover a subset of the observed calls. Agreement on these events and the
ranked windows does not establish identical whole-genome calls.

| Previously measured peptide | Source | HLA restriction | Source rank | Assembled by Isovar |
| --- | --- | --- | ---: | --- |
| AEAATLYGI | SF3B1 P718L | HLA-B*40:02 | 2 | Yes |
| FIDSEPALV | NOMO2 S687F | HLA-A*01:01 | 3 | Yes |
| AELLLLHGGAQL | CDKN2A A68fs | HLA-B*40:02 | 5 | No |
| AELLLLHGGA | CDKN2A A68fs | HLA-B*40:02 | 5 | No |
| LLESGGREDLTY | EPHB4 P346L | HLA-A*01:01 | 28 | Yes |

Run the benchmark evaluator on a downloaded ranking directory with
`python benchmarks/colo829.py evaluate DIR --json`. The
`matched_source_and_allele` count requires the peptide in a ranked window
with the expected gene and normalized variant, and a corresponding
source with a positive finite affinity for the restricted HLA allele.
This checks recovery of [historical observations](../benchmarks/colo829_ms_truth.yaml).
No new mass spectra were acquired. All five appeared in the predicted
protein sequences. The two CDKN2A peptides come from the same p16
window. A separate check verifies two distinct CDKN2A windows.

Both new runs passed seven worker checks and eleven offline checks.
Sample identity passed and BRAF V600E had RNA support. The cell line
retained a stromal-marker warning. All 16 translated fusions had RNA
junction reads and lacked DNA confirmation. All 13 fusion candidates
in the review report lacked expression scores. These are
[unresolved evidence fields](https://github.com/openvax/vaxrank/issues/1436).

---

## Wave 1 alignment workers

Version 0.3.28 adds multi-worker alignment for independent long reads. The
COLO829 runs through r29 used one worker per assay. Runs r30 and r31
used two and three workers per DNA assay, respectively. Both kept RNA
on a single worker.

### Planning and accounting

For each candidate the scheduler estimates the longer of the two parallel
paths, DNA alignment plus calling or RNA processing, then adds ranking.
It counts two groups of DNA workers, a single RNA worker when present,
the calling shards and one rank worker. With the default ceiling of 24
workers, additional chunks compete for the same budget as additional
shards. Worker count is distinct from peak concurrency.

Each CPU worker scans the whole source, even when it aligns only a fraction
of the reads. The model assumes 128 MiB/s per stream and overlaps that
scan with mapping. It charges for repeated reads, per-worker startup,
sorting, shard emission and merge overhead. It counts each part once for
regional handoff. Network contention, read length skew and queue delays
can change the outcome. The 30 GiB threshold for automatic splitting is
a conservative policy for small inputs.

For a reproducible **model example**, call
`magnetar.cloud_pipeline.runner.plan_cloud_topology` with
`input_sizes_bytes={"normal": 60229222292, "tumor": 59496303291, "rna": 13592276300}`
and the default GCP capacity assumptions. The planner may change the
shard count when the DNA worker count changes.

| DNA workers per assay | Shards | Total workers | DNA scanned | DNA minutes | Report minutes | Expected USD | With contingency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1, fixed | 5 | 9 | 111.5 GiB | 26.60 | 52.92 | 27.63 | 34.54 |
| 2, automatic | 4 | 10 | 223.0 GiB | 16.91 | 46.81 | 29.86 | 37.32 |

In v0.3.31 the RNA estimate uses the measured 12.659 GiB source size.
The old model assumed 23 GiB in the calibration tests and predicted only
17.52 minutes of compute at the real size. The revised model estimates
30.37 minutes of compute and 2.2 minutes for startup. These rates reflect
this Kinnex file and compression. The RNA worker takes 32.57 minutes in
this example. Its overlap with calling limits how much faster the report
can finish. Balanced mode
bounds modeled cost at 1.65 times the cheapest feasible plan and wall
time at 1.75 times the fastest. A speedup must cost at most $0.60 per
minute saved, including the final step on the cost and time frontier.
When the bounds conflict, planning stops before submission.

### Matching estimated and available machines

In r31 both plans selected six 192-vCPU G4 machines. The live calling
pools offered only 96- and 48-vCPU G4s, and all six callers ran on
96-vCPU machines. Starting in v0.3.31, a live plan considers only the
region and machine pairs shared by every calling pool. Ranking uses
its own eligible machines. The selected shape guides prewarming and
dispatch, subject to availability, quota and transfer checks.

In a read-only replay with six distinct Flex-Start forecasts, three
concurrent probes reduced preflight time from 35.18 to 17.79 seconds
with the same zone classifications. This single comparison excludes
VM startup. When RNA finishes last, a multi-shard run can now start
warming the ranking VM at the final indexed RNA pass after fusion
detection finishes. An active fusion task or missing index defers the
RNA signal to publication. All input receipts remain mandatory.

The rank estimate counts one visible GPU because the worker sets
`CUDA_VISIBLE_DEVICES=0` for Vaxrank. It uses 40 seconds for the L4
MHC batch at this workload and a provisional 1.5 multiplier on the
variable CPU and SV gathering times for G2 hosts after vCPU scaling.
The multiplier is based on one 32-vCPU run. Other G2 sizes have yet to
be benchmarked. Replaying the initial r31 capacity report with these
changes selects two workers per DNA sample, four G4-96 callers and a
G4-48 rank worker in balanced mode. This is a forecast.

### Replanning after DNA delivery

Starting with 0.3.29, full ultra runs with `--emit-per-chrom-cram` defer
GPU requests until both DNA assays publish all their parts. The controller
sums verified file sizes by chromosome and assay. It refreshes regional
quotas and forecasts, then repacks whole chromosomes using the measured
sizes and the calibrated contig weights. It reserves the estimated cost
of all alignment workers and accounts for any RNA work still in flight.
A fixed shard count stays fixed. The controller checks the revised budget
and actual placement candidates before submitting any calling job.

The remaining-time estimate includes cold GPU starts. Deferring placement
can add startup latency when capacity stays stable, but avoids paying for
speculative workers that the new plan would discard. The full-run budget
is in `budget.json`. The remaining plan in `topology-plan-wave2.json`
includes the Wave 1 spending estimate. These estimates are not invoices.

### Read accounting and validation

Workers number primary records in input order after excluding secondary
and supplementary records according to the [SAM specification](https://samtools.github.io/hts-specs/SAMv1.pdf).
Worker *k* takes records whose index modulo the worker count is *k*.
Each runs [minimap2](https://github.com/lh3/minimap2) against the same
complete reference. The secondary-output policy stays unchanged.
[Samtools merge](https://www.htslib.org/doc/samtools-merge.html) combines
coordinate-sorted parts inside each calling worker and retains one
read group for the assay. Both sets of receipts must account for every
primary read, including unmapped reads and excluded contigs, before calling.

The [test suite](../tests/test_topology_phase3_wave1_chunking.py) compares
mapped record multisets from one to four workers using synthetic reads
with duplicated regions, split mappings and modification tags. It checks
names, flags, positions, mapping quality, CIGAR, read groups and SA, MM and
ML tags. It exercises both BAM and CRAM handoffs and 500 seeded planning
scenarios. Header provenance, equal-coordinate ordering, downstream
variant calls and clinical equivalence are outside this comparison.
The new runs change several factors at once. To isolate the observed
[callset differences](https://github.com/openvax/magnetar/issues/363),
hold the reference, software, GPU type and chromosome groups fixed while
varying only the number of alignment workers. Then reuse one alignment
to test alternate chromosome groups. Compare exact alleles, normalized
structural events, phase blocks and ranked sources in each experiment.

In v0.3.30, matched tumor and normal DNA select the platform for alignment,
[DeepVariant](https://docs.nvidia.com/clara/parabricks/v4.8.0/tool-reference/tools/deepvariant),
[DeepSomatic](https://docs.nvidia.com/clara/parabricks/v4.8.0/tool-reference/tools/deepsomatic)
and [LongPhase](https://github.com/twolinin/LongPhase/blob/main/README.md).
ONT requires the ultra profile and CPU alignment. Tests check the generated
commands. The cloud benchmarks here use PacBio DNA. ONT accuracy and runtime
with this combination remain unmeasured.

A local COLO829 planning comparison with 99 placement candidates took
318.5 s with repeated remote image receipt reads and 22.6 s with one read
per invocation. Topology and budget outputs matched. This was one pair of
planning measurements. A launched controller already stages its receipt
locally, so the difference does not count toward cloud runtime savings.

## December 24 validation scope

Per-cell genotyping uses the compatible biopsy's declared somatic VCF.
A two-visit test reorders the assays and checks the selected DNA stage.
STARsolo and cellsnp-lite command tests use stand-ins. The native
[STARsolo](https://github.com/alexdobin/STAR/blob/master/docs/STARsolo.md)
and [cellsnp-lite](https://cellsnp-lite.readthedocs.io/en/latest/main/manual.html)
outputs still need a paired-library benchmark. The optional installation
floors now include the Vaxrank 3.156.0 T1K quality check and runplz 5.25.10
transfer checks. Historical benchmark environments are recorded separately.

For 10x data the preset and compiled workflow share the same worker for
selected V(D)J lanes and simpleaf quantification. Gene-level alevin-fry
matrices are transposed to feature-by-cell orientation and checked against
their row and column identifiers. Tests cover the conversion and library
matching. An end-to-end Cell Ranger and TCRsift run on a known paired
library is still pending.

The preset checks assay compatibility before execution. It collects matched-normal
HLA calls separately from tumor DNA and RNA. For paired HiFi DNA the second
caller is [pb-StarPhase](https://github.com/PacificBiosciences/pb-StarPhase/releases/tag/v2.3.0)
with the 20261030 database. For paired Illumina DNA it is LILAC.
Comparisons use unordered allele pairs at protein resolution. A missing allele
in tumor DNA alone does not establish loss of heterozygosity. Unresolved
class I comparisons block automated ranking.

Starting with v0.2.36 the preset starts pb-StarPhase after alignment,
before somatic calling, and measures time inside the typing task. The driver
uses runplz to verify a selected file inventory after postprocessing. A local
storage test covers the destination manifest and exclusion of prior designs.
Cloud provider performance and failure recovery remain unmeasured.

In v0.2.37, submitting a compiled workflow records external object
identities before worker allocation. Workers fetch individual files with
runplz and reject changes. A local test uses the COLO829 fixture generator
to create synthetic plain and compressed reads, then runs minimap2 and
samtools on both tumor and normal DNA. It checks sample headers and indexed
read retrieval for the HiFi and ONT presets. These checks test data flow.

Version 0.2.38 checks aligned sample headers and reference lengths. An optional
paired DNA panel triggers joint genotyping before somatic calling. The test
uses ten simulated sites to distinguish a matched pair from a deliberately
discordant pair. It measures failure handling, not sensitivity to contamination.
A separate local Trufflepig 1.33.5 check used 19,449 rows of aggregate SKCM
expression with the diagnosis withheld. The reported lineage was SKCM with
moderate confidence and RNA purity confidence was low. This aggregate test
checks the report contract and cannot establish accuracy on patient samples.

Version 0.2.39 uses one transcript-to-gene implementation in generated workers
and assembly. The compiled bulk RNA stage uses samtools to group alignments
by read name before [oarfish genome projection](https://github.com/COMBINE-lab/oarfish/tree/v0.14.0).
A local test of the generated worker recovered 100 of 100 synthetic alignments
for one annotated transcript. The single-cell path uses cell-barcode grouping
and separate matrix, barcode and feature outputs. This test covers bulk RNA only.

In v0.2.40, a generated workflow stage reads the normal alignment once
per worker, starts pb-StarPhase alongside T1K and records both results.
T1K uses [v1.0.10](https://github.com/mourisl/T1K/tree/v1.0.10) and
[IPD-IMGT/HLA 3.65.0](https://github.com/ANHIG/IMGTHLA/tree/3650).
A local T1K control used 25 exact copies of each HLA-A*01:01:01:01
and HLA-A*02:01:01:01 genomic reference sequence. Of 50 unpaired
reads (2,781 and 2,784 bases), T1K assigned 25 and returned a different
allele at quality zero. Magnetar retained this as a no-call. For 900
staggered fragments of 150 bases, T1K retained 893 for assignment and
called both expected alleles at quality 60. This tests the software
against its own reference. It does not measure performance on real HiFi
data or establish that fragmenting molecules supports independent calls.

Local regression tests cover read retention using samtools, allele disagreement,
mixed-platform planning, and receipt validation. The compiled workflow now
represents matched DNA alignments as separate indexed outputs. Schedule
estimates cover declared stages only. End-to-end accuracy, speed of the second
caller and time to verified delivery still require measurement on reference
samples. The historical times below predate these changes.

## 0. Completion & Timing Endpoint Definitions

Every benchmark entry in this report distinguishes **engineering targets**, **completed end-to-end runs**, **failed/incomplete runs**, and **component ablations**:

1. **Driver clock start**: Monotonic wall-clock starts at first input download (`download_start`) and also records initial job submission (`submit_start`) so provisioning and prewarm latency stay visible.
2. **Completed end-to-end result**: Requires (a) all mandatory alignment, calling, phasing, SV, RNA, and unified ranking stages exiting `0` (no silent stage drops), (b) both HLA ranking conditions (`all-five` and `hla-loh` replay) plus holistic Sleuth QC and DIA-MS control-peptide audit returning `PASS`, and (c) verified destination manifest upload and checksum verification in the results bucket.
3. **Partial or failed runs**: Runs without a verified endpoint are labeled **FAILED / INCOMPLETE** with their failure timestamp and omitted evidence classes; they are never reported as end-to-end wall times.
4. **Ranking scope disclosure**: Starting in `v0.2.49`, COLO829 `fast` and `ultra` runs include coding small variants, sanitized somatic SVs (`sv.vcf.gz`), and reconciled translated RNA fusions (`reconciled_fusions.translated.tsv` via `vaxrank_input_manifest.json`) by default, and sharded `ultra` always runs cross-shard translocation recovery (`translocation-recovery.json`). The `legacy` profile preserves the historical `coding_small_variants_baseline` scope (`coding.vcf.gz` + `germline-context.vcf` + `rna.bam` + `expression.tsv`).

---

## 1. Current `ultra` Architecture Measurements & Dec 23 `r13` Trace (Failed / Incomplete)

### 1.1 December 23, 2026 `r13` 4-Shard `ultra` Run — FAILED AT `136m 04s`

| Field | Value |
|---|---|
| **Run status** | **FAILED / INCOMPLETE** (no verified ranking or bucket endpoint) |
| **Code revision** | Pre-`#121` 4-shard `ultra` (`magnetar` prior to `v0.2.17`–`v0.2.25` correctness/latency fixes) |
| **Invocation & manifest** | `examples/colo829/launch_remote.py --pipeline-profile ultra` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (`GRCh38.d1.vd1` + `GENCODE v49`, ~125 GiB reset PacBio HiFi WGS + Kinnex FLNC RNA) |
| **Worker stack** | `runplz==5.21.2`, `clara-parabricks:4.8.0-1` (`sha256:44206e2b...3c`), `vaxrank==3.140.1`, `isovar==2.19.0`, `topiary==6.27.0` |
| **Cold/warm & resume** | Fresh cold run (no resumed patient artifacts); worker prewarming effectively inactive (`6m 50s` rank submit-to-start gap, fixed in `#159`) |
| **Omitted evidence classes** | `coding_small_variants_baseline` ranking scope (SV/fusion candidates not fed to Vaxrank); 4 unbalanced shards (`320–1,139 Mb`) without cross-shard translocation recovery |
| **QC / upload boundary** | Not reached (failed inside `rank_unified` before audit and bucket verification) |

Cumulative elapsed milestones reconstructed from `r13` worker records:

| Milestone | Cumulative Elapsed | Notes |
|---|---:|---|
| Normal WGS aligned & sharded | `30m 24s` | Whole-chromosome BAM split |
| Tumor WGS aligned & sharded | `32m 18s` | Concurrent with Normal WGS |
| Kinnex RNA aligned, quantified & fused | `48m 39s` | Single-pass `minimap2` + `sa_stream_fix` + `oarfish` + `pbfusion` |
| First DNA `call_phase_shard` complete | `57m 30s` | Fastest shard (`320 Mb`) |
| Last DNA `call_phase_shard` complete | `89m 28s` | Slowest shard (`1,139 Mb`); spent `10m 59s` post-HiPhase before publishing (addressed by `#158`) |
| `rank_unified` submitted | `89m 40s` | Waited for all 4 full shard deliveries |
| `rank_unified` worker started | `96m 30s` | `6m 50s` cold startup gap (addressed by `#159`) |
| `rank_unified` failed | `136m 04s` | **No verified endpoint**; received `18,833 MiB` inputs including `10,613 MiB` full RNA BAM+BAI |

### 1.2 Balanced Whole-Chromosome Sharding Layout (Static Length Audit; Full Delivery Pending)

Independent recomputation of whole-chromosome shard genomic lengths after the `#121` greedy balancing change:

| Configuration | Smallest Shard | Largest Shard | Max/Min Ratio | Measured Full-Run Wall-Clock |
|---|---:|---:|---:|---|
| `r13` legacy 4-shard (`ultra`) | `320 Mb` | `1,139 Mb` | `3.56x` | Failed at `136m 04s` |
| Balanced 4-shard (`v0.2.16+`) | `767 Mb` | `776 Mb` | `1.01x` | Pending live run |
| Balanced 6-shard (`v0.2.16+`) | `508 Mb` | `521 Mb` | `1.03x` | Completed (`r21` `v0.2.74`: **`1h 31m 18s`** total, Wave 1+2 **`52m 42s`**, 6 shards `14.1–19.8m`, `5/5` DIA-MS controls, `correctness_gates.passed == True`; prior `r16` `v0.2.66`: `2h 07m 01s`) |

### 1.3 January 1, 2027 `r29` Cold 6-Shard `auto`/`ultra` (`v0.3.23` + `vx452-fb0214` + `HLA-C*07:01` + `vaxrank 4.5.2` + `flyby 0.2.14`) — COMPLETED & VERIFIED (`1h 08m 25s` reads → report / `1h 13m 21s` DAG / `$41.75`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 7/7 gates green, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2027-01-01-03h31m11s-pacbio-full-colo829-1a25224b9a` on `magnetar v0.3.23` + prebaked image `magnetar-worker-grch38-gencode49-pb48-vx452-fb0214-20261231` (`id: 7785665358569627197`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto --limit-usd 100` on `benchmarks/colo829-gdc-v49.yaml` (`HLA-C*07:01`, archived at `gs://magnetar-experiments-us-east1/2026-12-31-23h18m-colo829-r29/`, `521.26 MiB` retained across `200` objects; SNVs/indels + SVs + fusions) |
| **Worker stack** | `runplz==5.31.1`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, `spearfish v0.5.1`, `isobath==0.5.0`, IPD-IMGT/HLA `3650`, `flyby==0.2.14`, `vaxrank==4.5.2`, `isovar==2.41.3`, `topiary==6.73.2`, `varcode==15.21.15`, `mhctools==4.55.2`, `pyensembl==2.48.10`, `orfdata==0.89.1`, `parakeet==2.3.0`, `mhcflurry==2.5.47`, `pirlygenes==6.5.3` |
| **Wall clock & cost** | **`1h 08m 25s` (`4,105.4s`)** reads-to-Vaxrank-report (`1h 08m 28s` reads-to-`rank_unified` end, `1h 09m 57s` reads-to-GCS-verified); **`1h 13m 21s` (`4,401.0s`)** DAG elapsed; **`$41.75`** actual all-in GCP spend (`3x n2d-standard-224` Wave 1 `$13.96` + `6x a3-highgpu-2g` Wave 2 `$24.31` + `1x a3-highgpu-1g` Wave 3 `$2.36` + `e2-standard-4` controller `$0.20` + `46.12 GiB` cross-region egress `$0.92`) |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`)** | **`23m 33s`** DNA compute (`tumor` `23m 01s`, `normal` `23m 33s`); `rna` **`30m 14s`** compute (`spearfish` raw-read alignment `36.6s`, 100% off critical path) |
| **Wave 2 (`6x a3-highgpu-2g`, `us-central1-a/b`)** | **`28m 25s`** Wave 2 wall (`8m 28s` G4 stockout + Flex-Start fallback/boot + `19m 57s` compute across 6× `a3-highgpu-2g`: `shard_01` `11m 11s`, `shard_03` `11m 45s`, `shard_02` `13m 29s`, `shard_00` `14m 35s`, `shard_05` `14m 40s`, `shard_04` `17m 15s`) |
| **Wave 3 (`rank_unified` on prewarmed `a3-highgpu-1g`, `us-central1-a`)** | **`14m 41s`** (`880.6s`) compute (`1m 48s` handoff/startup wait): `setup_and_transfer` `47.4s`, `gather_small_variants` `11.9s`, `filter_for_evidence` `8.3s`, `gather_germline_archive` `14.7s`, `parakeet_dna_profile` `28.6s` (`flyby 0.2.14` CN `17.78s` + `41,884`-variant clonality **`0.79s`** vs `2.10s` in `0.2.7`), `gather_sv_and_translocations` `132.7s`, `fusion_reconcile_and_translate` `12.4s`, `sleuth_and_profiler` `247.3s` (overlapped), **`vaxrank 4.5.2` `648.1s` (`10m 48s`)** on 26-vCPU `a3-highgpu-1g` with `Batched MHC prediction` `22.5s` and WeasyPrint `vaccine_report.pdf` **`7.3s` / `165 KiB`** (down from `241s` / `6.48 MB` in `r28`, fixing [`openvax/vaxrank#1414`](https://github.com/openvax/vaxrank/issues/1414)) |
| **Verified outputs** | `42,426` somatic small variants, `8,084,646` phased germline calls, `163` SVs (`16` cross-shard BNDs / `8` mate pairs), `16` translated RNA fusions, `181` ranked windows, `650` isovar rows, `197,060` Parquet epitopes, `8/8` vaccine design deliverables; **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A` dual-frame ×2, `#28 EPHB4`) plus `BRAF V600E` RNA support; **`HLA-C*07:01`** verified across `ranked.csv`, `epitopes.parquet`, `tumor_board_report.yaml`, and `flyby 0.2.14` (`1,514` RNA reads, `dna_frac=0.338`, `rna_frac=0.268`; `HLA-B*08:01` `1,291` RNA reads); live `flyby 0.2.14` (`purity=1.0`, `ploidy=3.118`, `WGD=true`, `XY`, `62` segments, `4` CCF clusters, `SKCM` `#1/142`, focal `PTEN` deletion `DEL:sh02_severus_DEL977` inside chr10q `2+0` LOH + `B2M` LOH + `STAT3` SV); `#316` auto-reaped `49.52 GB` (`46.12 GiB`) across 9 stages. |

### 1.4 December 31, 2026 `r28` Cold 6-Shard `auto`/`ultra` (`v0.3.22` + `vx440-fb027` + 6/6 Blackwell + Live `flyby 0.2.7`) — COMPLETED & VERIFIED (`54m 40s` reads → report / `58m 32s` DAG / `$31.03`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 7/7 gates green, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2026-12-31-15h01m03s-pacbio-full-colo829-9308fab239` on `magnetar v0.3.22` + prebaked image `magnetar-worker-grch38-gencode49-pb48-vx440-fb027-20261231` (`id: 737774143530586836`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto --limit-usd 100` on `benchmarks/colo829-gdc-v49.yaml` (archived at `gs://magnetar-experiments-us-east1/2026-12-31-14h59m-colo829-r28/`, `529.3 MiB` retained; SNVs/indels + SVs + RNA fusions) |
| **Worker stack** | `runplz==5.30.1`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, `spearfish v0.5.1`, IPD-IMGT/HLA `3650`, `flyby==0.2.7`, `vaxrank==4.4.0`, `isovar==2.41.2`, `topiary==6.72.0`, `varcode==15.21.15`, `mhctools==4.55.1`, `pyensembl==2.48.10`, `orfdata==0.89.1`, `parakeet==2.2.0`, `mhcflurry==2.5.47`, `pirlygenes==6.5.3` |
| **Wall clock & cost** | **`54m 40s` (`3,280.0s`)** reads-to-Vaxrank-report (`49m 04s` reads-to-`ranked.csv`, `50m 17s` reads-to-ASCII report, `54m 17s` reads-to-PDF, `56m 08s` reads-to-GCS-verified); **`58m 32s` (`3,512.5s`)** DAG elapsed; `1h 01m 38s` controller launch-to-exit; **`$31.03`** actual all-in GCP spend (`3x n2d-standard-224` Wave 1 `$15.47` + `6x g4-standard-96` Wave 2 `$12.76` [`$1.79`–`$2.47`/shard] + `1x g4-standard-48` Wave 3 `$1.70` + `e2-standard-4` controller `$0.18` + `46.14 GiB` actual egress `$0.92`) |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`)** | **`23m 04s`** DNA compute (`tumor` `23m 03s` / `15.68 GB` CRAM v3.1, `normal` `23m 04s` / `15.55 GB` CRAM v3.1); `rna` **`31m 23s`** compute (`spearfish` `3m 04s`, finished `2m 18s` before Wave 2, 100% off critical path) |
| **Wave 2 (`6x g4-standard-96`, `us-central1-b`)** | **`11m 48s`** Wave 2 wall across all 6 Blackwell shards (`shard_01` `5m 48s` compute, `shard_03` `6m 55s`, `shard_05` `6m 57s`, `shard_00` `7m 00s`, `shard_02` `7m 41s`, `shard_04` `8m 58s`) |
| **Wave 3 (`rank_unified` on prewarmed `g4-standard-48`, `us-central1-b`)** | **`15m 05s`** (`904.8s`) compute: `setup_and_transfer` `12.7s` (`100` inputs / `17.04 GiB` verified), `gather_small_variants` `10.8s`, `filter_for_evidence` `4.5s`, `gather_germline_archive` `8.4s`, `parakeet_dna_profile` `17.8s` (`flyby 0.2.7` CN `8.86s` + `41,884`-variant Parakeet clonality `2.10s`), `gather_sv_and_translocations` `85.9s`, `fusion_reconcile_and_translate` `8.2s`, `sleuth_and_profiler` `163.5s` (overlapped), **`vaxrank 4.4.0` `780.4s` (`13m 00s`)** (including `241s` WeasyPrint PDF rendering all `42,044` WGS clonality rows; filed as [`openvax/vaxrank#1414`](https://github.com/openvax/vaxrank/issues/1414) and fixed in `vaxrank 4.5.2`) |
| **Verified outputs** | `42,426` somatic small variants, `8,084,646` phased germline calls, `163` SVs (`16` cross-shard BNDs / `8` mate pairs), `16` translated RNA fusions, `181` ranked windows, `650` isovar rows, `197,060` Parquet epitopes (predicted in `19s`), `8/8` vaccine design deliverables; **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A` dual-frame ×2, `#28 EPHB4`); live `flyby 0.2.7` (`purity=1.0`, `ploidy=3.12`, `WGD=true`, `XY`, `62` segments, `4` CCF clusters, `SKCM` `#1/142` [`0.815`], focal `PTEN` deletion `DEL:sh02_severus_DEL977` inside chr10q `2+0` LOH surfaced in `disrupted_immune_genes`); Sleuth `SKCM` + `PATIENT_IDENTITY_VERIFIED` + `BRAF`; `CrossRegionEgressBudget` `tier=normal` (`139.8 / 512 GiB` reserved, `46.14 GiB` actual); `#316` auto-reaped `49.52 GB` across 9 stages. |

### 1.5 December 31, 2026 `r27b` Cold 6-Shard `auto`/`ultra` (`v0.3.19` + `vx410` + Tail-Aware Wave 3 Prewarm) — COMPLETED & VERIFIED (`1h 02m 13s` reads → report / `1h 08m 02s` DAG / `$39.72`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 7/7 gates green, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2026-12-31-02h11m12s-pacbio-full-colo829-5c8e2d44e6` on `magnetar v0.3.19` + prebaked image `magnetar-worker-grch38-gencode49-pb48-lp212-vx410-20261230` (`id: 5199846445080384868`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto --limit-usd 100` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (archived at `gs://magnetar-experiments-us-east1/2026-12-31-02h07m-colo829-r27b/`, `500.81 MiB` retained across `184` objects) |
| **Worker stack** | `runplz==5.30.0`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, `spearfish v0.5.1`, IPD-IMGT/HLA `3650`, `vaxrank==4.1.0`, `isovar==2.40.0`, `topiary==6.68.0`, `varcode==15.21.14`, `mhctools==4.55.0`, `pyensembl==2.48.10`, `orfdata==0.89.0`, `parakeet==2.2.0`, `mhcflurry==2.5.46`, `pirlygenes==6.5.3` |
| **Wall clock & cost** | **`1h 02m 13s` (`3,732.7s`)** reads-to-Vaxrank-report (`1h 03m 41s` reads-to-GCS-verified); **`1h 08m 02s` (`4,082.1s`)** DAG elapsed; **`1h 13m 36s`** controller launch-to-exit; **`$39.72`** actual all-in GCP spend (`$38.79` VM create→delete + disks + `$0.92` actual `46.12 GiB` egress + controller VM; `$33.87` stage compute subtotal) |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`)** | **`23m 41s`** DNA compute (`tumor` `22m 27s` / `15.68 GB` CRAM v3.1, `normal` `23m 41s` / `15.55 GB` CRAM v3.1); `rna` **`30m 03s`** compute (`align_rna` `26m 50s` + `oarfish --reads --mapper spearfish` `3m 04s`, 100% off critical path) |
| **Wave 2 (`2x g4-standard-96` + `4x a3-highgpu-2g`, `us-central1`)** | **`25m 45s`** Wave 2 wall: `g4-standard-96` (96 vCPU, 2x Blackwell) ran `shard_00` in **`6m 53s`** (`$1.77`) and `shard_03` in **`7m 17s`** (`$1.60`); `shard_01/02/04/05` spilled to 52-vCPU `a3-highgpu-2g` (`10m 50s`–`16m 12s` compute, `$4.22`–`$5.49` each) after `90s` Flex-Start timeout in `us-central1-b` (`c`/`f` were trimmed). Addressed in `v0.3.20` (1 rotated alternate `g4-standard-96` zone + `120s` proven-sibling stockout cooldown). |
| **Wave 3 (`rank_unified` on prewarmed `g4-standard-48`, `us-central1-b`)** | **`10m 54s`** (`653.8s`) compute (`$1.33` all-in including 5m prewarm/prestaging): `v0.3.17` tail-aware prewarmer reused `g4-standard-48` in **`0.001s`**, prestaged `17.16 GB` (`rna.bam` + 5 shards) + `1.14 GB` (`shard_04`), verified 100 inputs (`17.04 GiB`) in `26.6s` (`setup_and_transfer` `12.8s`), `gather_small_variants` `10.6s`, `filter_for_evidence` `4.3s`, `gather_sv_and_translocations` `85.1s`, `fusion_reconcile_and_translate` `7.8s`, `parakeet_dna_profile` `13.9s`, `sleuth_and_profiler` `161.2s` (overlapped), **`vaxrank 4.1.0` `531.2s` (`8m 51s`)**. |
| **Verified outputs** | `181` ranked windows, `650` isovar rows, `197,060` Parquet epitopes, `8/8` vaccine design deliverables; **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A` dual-frame ×2, `#28 EPHB4`); Parakeet CN (`purity=1.0`, `ploidy=3.05`, `72` segments, `XY`) & clonality (`3` clusters, `5.61s`, `median_prob=0.9977`); Sleuth `SKCM` + `paired_identity=passed`; `CrossRegionEgressBudget` `tier=normal` (`121.7 / 512 GiB` reserved, `46.1 GiB` actual); `#316` auto-reaped `49.52 GB` across 9 stages. |
| **Prior attempt `r27` (FAILED)** | `2026-12-31-01h17m-colo829-r27` (`v0.3.18`) ran Wave 1 (`normal` `29m 51s`, `tumor` `28m 37s`, `rna` `31m 44s` w/ `spearfish` `40s`) then failed Wave 2 in `1.8s` with GCE 400 from a mistyped `--remote-subnet`; fixed via preflight subnet validation in `#337` (`v0.3.19`). |

### 1.6 December 30, 2026 `r26` Cold 6-Shard `auto`/`ultra` CRAM v3.1 + `spearfish` + `#327` Egress Guard Run (`v0.3.15`) — COMPLETED & VERIFIED (`1h 20m 44s` submit / `1h 16m 26s` reads → report)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 7/7 gates green, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2026-12-30-21h41m09s-pacbio-full-colo829-8abe04b9eb` on `magnetar v0.3.15` (`b7b0fc8`) + prebaked image `magnetar-worker-grch38-gencode49-pb48-lp212-vx406-20261230` (`id: 4097953369607947965`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto --limit-usd 100` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (archived at `gs://magnetar-experiments-us-east1/2026-12-30-21h38m-colo829-r26/`, `500.85 MiB` retained across `184` objects) |
| **Worker stack** | `runplz==5.29.0`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, `spearfish v0.5.1`, IPD-IMGT/HLA `3650`, `vaxrank==4.0.5` (Parquet v2), `isovar==2.39.20`, `topiary==6.66.0`, `varcode==15.21.14`, `mhctools==4.54.1`, `orfdata==0.89.0`, `parakeet==2.2.0`, `mhcflurry==2.5.46`, `pirlygenes==6.5.3` |
| **Wall clock & cost** | **`1h 20m 44s` (`4,843.8s`)** submit-to-verified; **`1h 16m 26s` (`4,586.2s`)** reads-to-Vaxrank-report (`1h 17m 53s` reads-to-GCS-verified); **`$38.42`** actual GCP spend (`$37.27` across 12 worker VMs + `$0.22` controller + `$0.92` for `46.12 GiB` cross-region egress) |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`, CRAM v3.1 + `spearfish`)** | **`24m 10s`** DNA compute (`tumor` `23m 05s` worker / `15.68 GB` CRAM v3.1, `normal` `24m 10s` worker / `15.55 GB` CRAM v3.1); `rna` **`32m 33s`** worker (`align_rna` `29m 16s` + `oarfish --reads --mapper spearfish` **`3m 07s`**, finishing **27m 56s** ahead of Wave 2 and completely off the critical path) |
| **Wave 2 (`5x a3-highgpu-2g` + `1x a3-highgpu-1g`, `us-central1`)** | **`37m 09s`** Wave 2 wall: `shard_01` `9m 30s` compute, `shard_05` `13m 00s`, `shard_03` `13m 20s`, `shard_02` `13m 28s`, `shard_04` `15m 28s` (all `2x H100`); `shard_00` suffered a pre-SSH dead boot on `a3-highgpu-2g` (`us-central1-a`) and downgraded immediately to `1x H100` (`a3-highgpu-1g`, `21m 30s` compute / `24m 24s` stage). `LongPhase v2.1.2` finished 100% behind `DeepSomatic` on all 6 shards; `severus_and_cn` ran `2m 57s–4m 26s` per shard. |
| **Wave 3 (`rank_unified` on `g4-standard-48`, 1x Blackwell, `us-central1-b`)** | **`11m 38s`** (`698.1s`) worker compute (`+3m 32s` cold boot after the 4-of-6 prewarmed `a3-highgpu-1g` expired its `300s` idle timer while `shard_00` lagged): `setup_and_transfer` `44.9s` (`rna_fetch_tail_wait_s=21.4s`), `gather_small_variants` `9.3s`, `filter_for_evidence` `4.2s`, `gather_germline_archive` `10.6s`, `parakeet_dna_profile` `14.0s`, `gather_sv_and_translocations` `84.7s`, `fusion_reconcile_and_translate` `8.2s`, `sleuth_and_profiler` `187.3s` (overlapped), **`vaxrank 4.0.5` `523.0s` (`8m 43s`)**. |
| **Verified scientific & operational gates** | `42,426` somatic small variants, `8,084,646` phased germline calls, `163` somatic SVs (`16` cross-shard BND records / `8` mate pairs), `16` translated RNA fusions, `181` ranked windows (`197,060` Parquet epitopes); **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A` dual-frame ×2, `#28 EPHB4`); **5/5 HLA alleles intact** (`chr6p_mhc_loh=false`, `B2M LOH=true`); Parakeet 2.2.0 CN (`0.86s`, `purity=1.0`, `ploidy=3.05`, `WGD=true`, `sex=XY`, `72` segments) and clonality (`5.61s`, `3` clusters, `healthy=true`, `median_prob=0.9977`); Sleuth `SKCM` + `PATIENT_IDENTITY_VERIFIED`; `CrossRegionEgressBudget` `tier=normal` (`72.1 / 512 GiB`, `0` degradations); `#316` scratch auto-reap deleted `49.52 GB` across 9 ephemeral stages. |
| **Wave 2 tail fixes shipped in `v0.3.17`** | (1) One zone-avoiding retry on the same multi-GPU shape (`gpu_count >= 2`) after a confirmed-deleted dead boot (`WorkerBootError(worker_released=True)`) before downgrading to `1x H100`; (2) gate Wave 3 prewarming on all 6 Wave 2 shards reaching `severus_and_cn` (`emit_telemetry("admit", "severus_and_cn")`) with `idle_seconds=450`. |

### 1.7 December 30, 2026 `r25b` Cold 6-Shard `auto`/`ultra` `spearfish` Run (`v0.3.11`) — FAILED / INCOMPLETE (`isovar#1115`)

| Field | Value |
|---|---|
| **Run status** | **FAILED / INCOMPLETE** (Wave 3 crashed inside `isovar 2.39.16` `TypeError` sorting tied `int`/`None` spans in `aligned_position_spans`, [`openvax/isovar#1115`](https://github.com/openvax/isovar/issues/1115), fixed in `isovar 2.39.20`; no verified ranking endpoint) |
| **Run ID / revision** | `2026-12-30-19h14m-colo829-r25` on `magnetar v0.3.11` + `vx405` (`runplz==5.28.2`, `vaxrank==4.0.5`, `isovar==2.39.16`, `topiary==6.64.0`, `spearfish==0.5.1`) |
| **Completed Wave 1 + Wave 2 milestones** | Wave 1 + Wave 2 completed in **`43m 36s`** on `3x n2d-standard-224` + `6x g4-standard-96` (Blackwell), with `spearfish` cutting RNA quantification from `10m 13s` down to **`54s`** and removing `rna` from the critical path. |

### 1.8 December 30, 2026 `r23` Cold 6-Shard `auto`/`ultra` CRAM v3.1 + Blackwell Prestage + `#314` Parakeet Run (`v0.3.8`) — COMPLETED & VERIFIED (`1h 07m 20s` submit / `1h 03m 16s` reads → report)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 7/7 gates green, `scope: whole_genome`, `failed_gates: []`, zero stage retries) |
| **Run ID / revision** | `2026-12-30-05h03m57s-pacbio-full-colo829-9254b9eb00` on `magnetar v0.3.8` (`1d878a2`) + patient-agnostic prebaked image `magnetar-worker-grch38-gencode49-pb48-lp212-vx402-20261230` (`id: 3284947151743433572`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (archived at `gs://magnetar-experiments-us-east1/2026-12-30-05h05m-colo829-r23/`, `538.6 MiB` retained across `184` objects) |
| **Worker stack** | `runplz==5.28.1`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, IPD-IMGT/HLA `3650`, `vaxrank==4.0.2` (Parquet v2), `isovar==2.39.11`, `topiary==6.55.4`, `varcode==15.21.13`, `mhctools==4.52.34`, `orfdata==0.89.0`, `parakeet==2.1.0`, `mhcflurry==2.5.46`, `pirlygenes==6.5.3` |
| **Wall clock** | **`1h 07m 20s` (`4,040.2s`)** submit-to-verified (`-26m 03s` vs `r22`, `-23m 58s` vs `r21`); **`1h 03m 16s` (`3,796.4s`)** first-download-to-Vaxrank-report (`1h 04m 55s` first-download-to-GCS-verified); **Wave 1 + Wave 2 DNA finished in `45m 33s` (`2,733.4s`)** |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`, CRAM v3.1)** | `normal` **28m 37s** (`1,717.3s` stage / `23m 50s` compute, `15.55 GB` CRAM v3.1), `tumor` **32m 46s** (`1,966.4s` stage / `22m 42s` compute, `15.68 GB` CRAM v3.1, `+5m 26s` cold freshly-baked 1 TB image-hydration boot lag), `rna` **47m 57s** (`2,876.7s` stage / `38m 37s` compute: `align_rna` `28m 30s` + `oarfish 0.14` `9m 57s` [`9m 46.8s` single-threaded genome-BAM projection + `1.30s` EM], `+5m 20s` cold boot lag; **finished 3m 00s after all 6 Wave 2 DNA shards**) |
| **Wave 2 (`6x g4-standard-96`, 2x Blackwell each, `us-central1-b`)** | **`12m 24s` total Wave 2 wall** (`744.5s` from `tumor` done to all 6 shards verified; 7/7 prewarm hits, `10/12` CRAMs prestaged via `runplz 5.28.1` cutting `setup_and_transfer` to **`8.6–9.0s`** on 5 prestaged shards, `28.8s` on non-prestaged `shard_04`): `shard_01` **`5m 15s` compute / `7m 01s` stage**, `shard_05` `6m 31s` / `11m 26s`, `shard_00` `6m 33s` / `8m 27s`, `shard_03` `6m 44s` / `10m 29s`, `shard_02` `7m 27s` / `9m 27s`, `shard_04` `9m 26s` / `11m 34s`. DeepVariant `49–68s`, LongPhase 100% hidden behind DeepSomatic (`117–201s`). |
| **Wave 3 (`rank_unified` on prewarmed `g4-standard-48`, 1x Blackwell, `us-central1-b`)** | **`18m 30s`** (`1,110.5s` stage / `1,008.8s` worker compute; `94s` prewarm reuse): `setup_and_transfer` `41.4s` (`rna_fetch_tail_wait_s=12.95s`), `gather_small_variants` `9.8s`, `filter_for_evidence` `4.2s`, `gather_germline_archive` `10.7s` + `parakeet_dna_profile` `13.8s` + `sleuth_and_profiler` `180.1s` (all 3 overlapped, `0s` critical path), `gather_sv_and_translocations` `86.6s`, `fusion_reconcile_and_translate` `8.1s`, **`vaxrank 4.0.2` `843.1s` (`14m 03s`)** (`isovar 2.39.11` `128s`, GPU MHCflurry `21.3s + 1.7s`, CPU `score+self+wt_collect` `279.4s`, post-batch unfiltered rows `156s`, sequential writers/constructs/PDF `128s`). |
| **Verified scientific & QC deliverables** | `42,426` somatic small variants, `8,084,646` phased germline calls, `163` somatic SVs, `170` ranked windows (`259,825` epitopes); **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A p16INK4a` + `#1 CDKN2A p14ARF`, `#28 EPHB4`); **5/5 HLA alleles intact** (`chr6p_mhc_loh=false`, `B2M LOH=true`); **Parakeet 2.1.0 CN + clonality (`#314` fix verified live)**: CN in `0.84s` (`purity=1.0`, `ploidy=3.05`, `WGD=true`, inferred sex `XY`, `142` zero-depth bins excluded, male `chrX` `2+0`, male `chrY` `0+0`, matched natively into `vaxrank/tumor_board_report.yaml` e.g. `CDKN2A` `cn=2+0`, `dna_ccf=0.9678`) and clonality in `5.59s` (`3` distinct clusters, `elbo=-7848.3` [`+1,136 nats` vs `r22`], `median_assignment_prob=0.9977`, `fit_health.healthy=true`); Sleuth `SKCM` + `paired_identity=passed` + `BRAF`; all 8 peptide (`20`) and mRNA (`2`) constructs verified. |
| **Next `<60m` & `<40m` levers identified** | (1) **`v0.3.9` immediate `<60m`**: bump worker pins to `vaxrank==4.0.3` (`#1398` eliminating `279s + 156s + 30s + 18s`), `topiary==6.58.0`, `isovar==2.39.13` + auto-reap ephemeral GCS scratch (`#316`). (2) **Post-`<60m` (`~35m`)**: decouple single-threaded `oarfish --genome-alignments` (`9m 47s`) from `align_rna` (`28m 30s`) / shard `rna` 2-way, shrink worker boot disk (`1 TB -> ~250 GB` + Local NVMe) to remove `+5m 26s` cold image-hydration lag, prestage `rank_unified` inputs during idle prewarm, and parallelize Vaxrank's `128s` serial output-writer tail. |

### 1.9 December 29, 2026 `r22` Cold 6-Shard `auto`/`ultra` CRAM v3.1 + `vaxrank 4.0.0` Run (`v0.3.4`) — COMPLETED & VERIFIED (`1h 33m 23s`; Wave 3 `22m 37s`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, 11/11 gates green, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2026-12-29-21h03m00s-pacbio-full-colo829-854a9d5b41` on `magnetar v0.3.4` + patient-agnostic prebaked image `magnetar-worker-grch38-gencode49-pb48-lp212-vx400-20261229` (`id: 648965425418838721`) |
| **Invocation & manifest** | `magnetar cloud launch --pipeline-profile auto --wgs-format cram --stream-reads --gcs-composite-parts 16` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (archived at `gs://magnetar-experiments-us-east1/2026-12-29-21h00m-colo829-r22/`; in `v0.3.5+` CRAM v3.1, composite uploads, and streaming are automatic scheduler policies) |
| **Worker stack** | `runplz==5.28.1`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, IPD-IMGT/HLA `3650`, `vaxrank==4.0.0` (Parquet v2), `isovar==2.39.6`, `topiary==6.54.0`, `varcode==15.21.13`, `mhctools==4.52.32`, `orfdata==0.88.0`, `parakeet==2.0.0`, `mhcflurry==2.5.45`, `pirlygenes==6.5.3` |
| **Wall clock** | **`1h 33m 23s` (`5,603.0s`)** submit-to-verified (`1h 30m 02s` first-download-to-delivery): Wave 3 dropped **16m** (`38m 36s -> 22m 37s`), offset by `+26m` Wave 2 Flex-Start zone-stockout wait during peak `us-central1` contention |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`, CRAM v3.1)** | `normal` **31m 36s** (`1,896.0s` stage / `23m 01s` compute, **`15.55 GB` CRAM v3.1** — **74.6% smaller** than `r21`'s `61.13 GB` BAM), `tumor` **31m 51s** (`1,911.4s` stage / `24m 05s` compute, **`15.68 GB` CRAM v3.1** — **74.2% smaller**), `rna` **45m 38s** (`2,737.9s` stage / `40m 59s` compute, `11.16 GB` BAM; 100% hidden behind Wave 2) |
| **Wave 2 (`4x a3-highgpu-2g` + `2x a3-highgpu-1g`, `us-central1`)** | CRAM v3.1 cut shard `setup_and_transfer` **3.5x** (`27.5–36.5s` vs `110.2s` in `r21`). Fastest shard ever: `shard_01` (**`9m 20s` compute / `11m 03s` stage wall** on prewarmed `a3-highgpu-2g`); `shard_05` `14m 46s` compute (`16m 38s` stage), `shard_02` `15m 45s` (`17m 43s`), `shard_04` `16m 10s` (`18m 09s`), `shard_00` `20m 21s` (`28m 12s`, `1x H100`), `shard_03` `22m 08s` (`29m 49s`, `1x H100`). Placement contention (`180s` Flex-Start waits across 3 zones + unverified `us-central1` G4 probe before proven `a3-highgpu-1g` + late CRAM-upload prewarm trigger) added `~26m` — addressed in `v0.3.6`. |
| **Wave 3 (`rank_unified` on prewarmed `a3-highgpu-1g`, `us-central1-b`)** | **`22m 37s`** (`1,461.9s` stage / `1,356.8s` worker; `1s` prewarm reuse): `setup_and_transfer` **`41.3s`** (4x faster than `r21` via deferred `rna.bam` overlap), `gather_small_variants` `11.0s`, `filter_for_evidence` `6.1s`, `gather_germline_archive` `14.7s`, `gather_sv_and_translocations` `118.7s` (overlapped with `sleuth_and_profiler` `209.8s`), `fusion_reconcile_and_translate` `10.0s`, **`vaxrank 4.0.0` `1,149.4s` (`19m 09s`, `-11m 20s` vs `r21`!)** (`isovar` `176s`, GPU MHCflurry `25.4s + 2.3s`, `score+self+wt_collect` `391.8s`, post-batch `231s`, reports/Parquet `171s`). Downstream `vaxrank 4.0.0` Parquet LOH rescore (`--external-input epitopes.parquet`) completed in **`41.8s`** locally (**10x faster** than `r21`'s `416.2s`!). |
| **Verified scientific & QC deliverables** | `42,426` somatic small variants (`487` coding, `14.32 mut/Mb`, `SBS7a 54%`, HRD `35`), `8,084,646` phased germline calls, `163` somatic SVs, `170` ranked windows (`363,755` Parquet epitope rows / `58.99 MB`); **5/5 COLO829 DIA-MS peptides recovered** (`#2 SF3B1 AEAATLYGI`, `#3 NOMO2 FIDSEPALV`, `#5 CDKN2A p16INK4a AELLLLHGGAQL/AELLLLHGGA`, `#28 EPHB4 LLESGGREDLTY`, plus `CDKN2A` dual reading frame `PASS` and `BRAF V600E` sentinel `PASS`); **5/5 HLA alleles intact** (`chr6p_mhc_loh=false`, `B2M LOH=true`); Sleuth QC `SKCM` + `paired_identity=passed`; all 8 peptide (`20`) and mRNA (`2`) vaccine design deliverables verified. |
| **Timing-driven improvements shipped (`v0.3.6`) & filed** | (1) Magnetar `v0.3.6`: fixed `dispatch.py:collect()` `handoff.commit()` ordering so `runplz 5.28.1` `WorkerPool.prestage()` actually runs on Wave 2 CRAMs and Wave 3 `rna.bam`, added early Wave 2 prewarming on `merge_{normal,tumor}` telemetry (`~3m` head start), halved `DEFAULT_FLEX_START_WAIT_SECONDS` (`180s -> 90s`), added live zone preference/rejection tracking and cross-region preferred-GPU demotion in `StockoutLedger`. (2) Upstream [`openvax/vaxrank#1397`](https://github.com/openvax/vaxrank/issues/1397): DNA-fallback `MutantProteinFragment.predicted_effect()` cache bypass (`391.8s`) + pooled `direct_input.py` `score_expr='1.0', min_epitope_score=0` override (`192.6s + 50s + 32s`) + duplicate MHCflurry model load (`24s`) — **~10–12m** upstream Wave 3 speedup. |
| **Live `--rna-antigen-subset` A/B parity (`#106`, closed)** | Benchmarked on `r22`'s full `17.22M`-read `11.14 GB` Kinnex `rna.bam` (`a3-highgpu-1g`): shrank to **`569.7 MB`** (**`19.55x` smaller / `94.88%` reduction**, `837,602` reads retained across `633` intervals / `113.6 Mb`, `skipped_resort=True`, `75.7s` build) with **100% bit-identical parity** on `isovar.csv` (`650/650`), `ranked.csv` (`170/170`), `passing.csv`, and direct HLA RNA allele counts (`A*01:01=9236, B*08:01=1295, B*40:02=3804, C*03:04=4139, C*07:06=1525`). Kept opt-in for archival/replay portability since `isovar` BAI random seeks on local NVMe are already fast (`176s` vs `198s`). |

### 1.10 December 29, 2026 `r21` Cold 6-Shard `auto`/`ultra` Run (`v0.2.74`) — COMPLETED & VERIFIED (`1h 31m 18s`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, `scope: whole_genome`, `failed_gates: []`, zero stage retries) |
| **Run ID / revision** | `2026-12-29-07h13m48s-pacbio-full-colo829-6af8b1707e` on `magnetar v0.2.74` (`8891724`) + prebaked image `magnetar-colo829-gdc-v49-pb48-20261229-v8` (`id: 7126884583011709226`) |
| **Invocation & manifest** | `examples/colo829/launch_remote.py --pipeline-profile auto --stream-reads --gcs-composite-parts 8` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (archived at `gs://magnetar-experiments-us-east1/2026-12-29-07h13m48s-colo829-r21/`) |
| **Worker stack** | `runplz==5.26.1`, `clara-parabricks:4.8.0-1`, `LongPhase v2.1.2`, IPD-IMGT/HLA `3650`, `vaxrank==3.165.0`, `isovar==2.39.1`, `topiary==6.50.0`, `varcode==15.21.12`, `mhctools==4.52.24`, `orfdata==0.86.0`, `parakeet==2.0.0`, `mhcflurry==2.5.45`, `pirlygenes==6.5.3` |
| **Wall clock** | **`1h 31m 18s` (`5,478.0s`)** cold end-to-end (`-35m 43s` vs `r16`); **Wave 1 + Wave 2 finished in `52m 42s` (`3,162.1s`)** |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`, `--stream-reads`)** | `tumor` **28m 35s** (`1,714.9s` stage / `21m 40s` compute), `normal` **30m 18s** (`1,817.7s` stage / `23m 06s` compute), `rna` **41m 16s** (`2,476.2s` stage / `38m 22s` compute; 100% hidden behind Wave 2) |
| **Wave 2 (`5x a3-highgpu-2g` + `1x g4-standard-48` on `shard_04`, `us-central1`)** | All 6 balanced shards started within 44s (`start_s=1931–1975s`, zero prewarm stall, zero L4/A100 hunt): `shard_01` **14m 07s**, `shard_03` **15m 55s**, `shard_00` **17m 02s**, `shard_04` **18m 16s** (1x Blackwell), `shard_02` **19m 20s**, `shard_05` **19m 48s**. `LongPhase v2.1.2` (`251.7–329.7s`) with level-0 NVMe scratch finished 100% behind `DeepSomatic` (`315.6–473.2s`) on every shard (`0.0s` phasing tail); DeepVariant `78.2–141.1s`, Severus + CN `161.9–253.7s`. |
| **Wave 3 (`rank_unified` on prewarmed `a3-highgpu-1g`, 1x H100, `us-central1-a`)** | **38m 36s** (`2,315.9s` stage / `2,203.9s` worker; zero stockout wait): `setup_and_transfer` `165.9s` (`18.60 GB`), `gather_small_variants` `11.3s`, `filter_for_evidence` `6.4s`, `gather_germline_archive` `15.4s` + `sleuth_and_profiler` `120.9s` + `gather_sv_and_translocations` `143.0s` (overlapped), `fusion_reconcile_and_translate` **`10.4s`** (8.4x faster than `r16`), **`vaxrank_all_five` `1,413.2s` (`23m 33s`)**, **`vaxrank_hla_loh` `416.2s` (`6m 56s`)**. |
| **Verified scientific & QC deliverables** | `42,426` somatic small variants, `8,084,646` phased germline calls, `163` somatic SVs (`147` intra-shard + `16` cross-shard BND records forming `8` intact mate pairs), `16` translated RNA fusions (`unranked_evidence_artifacts: []`); `168` ranked windows (`465,605` epitopes); **5/5 COLO829 DIA-MS peptides recovered** in both `all-five/ranked.csv` (`#2 SF3B1`, `#3 NOMO2`, `#5 CDKN2A p16INK4a`, `#28 EPHB4`) and `hla-loh/ranked.csv` (`#1 SF3B1`, `#2 NOMO2`, `#3 CDKN2A p16INK4a`, `#28 EPHB4`) with both `CDKN2A` reading frames (`p14ARF` + `p16INK4a`) independently retained; **5/5 HLA alleles intact** (measured in tumor DNA + Kinnex RNA, `chr6p_mhc_loh=false`, `B2M LOH=true` at `1,685 TPM`, `156` masked LOH epitopes with `0` leaks in `hla-loh`); Parakeet 2.0.0 OpenMP CN/LOH (`1.07s`, `purity=1.0`, `ploidy=3.0`, `WGD=true`, `79` segments) and clonality (`1.55s`); Sleuth QC (`PATIENT_IDENTITY_VERIFIED`, `SKCM`, `BRAF`); 20 peptide + 2 mRNA constructs + `sample_report.{yaml,html}` verified. |
| **Upstream & pipeline `<60m` follow-ups filed** | Vaxrank `30m 29s` CPU bottleneck (`46.7s` GPU vs `392.3s` `score+self+wt_collect`, `310s` post-predict, `175s` gzip writes, `416.2s` LOH rescore): [`openvax/vaxrank#1387`](https://github.com/openvax/vaxrank/issues/1387), [`#1389`](https://github.com/openvax/vaxrank/issues/1389) (`202k/280k` rows are wild-type reference self), [`#1390`](https://github.com/openvax/vaxrank/issues/1390) (fast columnar LOH rescore), [`#1391`](https://github.com/openvax/vaxrank/issues/1391) (`;NUSAP1` gene label + SV `FORMAT/VAF`/`DV`/`DR`). Isovar `261s` Kinnex RNA assembly: [`openvax/isovar#1068`](https://github.com/openvax/isovar/issues/1068) (reciprocal `BND` dedup + Kinnex budget), [`#1069`](https://github.com/openvax/isovar/issues/1069) (reuse open BAM handles). Idle warm-worker pre-staging: [`pirl-unc/runplz#473`](https://github.com/pirl-unc/runplz/issues/473) (paired with Magnetar `v0.2.75` deferred `rna.bam` overlap in `rank_unified`). |

### 1.11 December 28, 2026 `r16` Cold 6-Shard `auto`/`ultra` Run (`v0.2.66`) — COMPLETED & VERIFIED (`2h 07m 01s`)

| Field | Value |
|---|---|
| **Run status** | **COMPLETED & VERIFIED** (`correctness_gates.passed == True`, `scope: whole_genome`, `failed_gates: []`) |
| **Run ID / revision** | `2026-12-28-17h00m52s-pacbio-full-colo829-b338ac783b` on `magnetar v0.2.66` (`a3c56ca`) + prebaked image `magnetar-colo829-gdc-v49-pb48-20261228-v6` (`id: 2257140655809576846`) |
| **Invocation & manifest** | `examples/colo829/launch_remote.py --pipeline-profile auto --stream-reads --gcs-composite-parts 8` on [`benchmarks/colo829-gdc-v49.yaml`](../benchmarks/colo829-gdc-v49.yaml) (zero manual placement/overlap/translocation flags; archived at `gs://magnetar-experiments-us-east1/2026-12-28-17h00m52s-colo829-r16/`) |
| **Worker stack** | `runplz==5.25.19`, `clara-parabricks:4.8.0-1`, `vaxrank==3.161.13`, `isovar==2.35.0`, `topiary==6.48.3`, `varcode==15.21.10`, `mhctools==4.52.14`, `pyensembl==2.48.6`, `datacache==2.1.0`, `parakeet==1.55.15`, `mhcflurry==2.5.45`, `pirlygenes==6.5.3` |
| **Wall clock** | **`2h 07m 01s` (`7,621.5s`)** submit-to-verified-delivery (`17:02:20Z` -> `19:09:21Z`); **`2h 03m 01s` (`7,381.1s`)** first-download-to-delivery |
| **Wave 1 (`3x n2d-standard-224`, `us-east1-b`, `--stream-reads`)** | `tumor` **32m 04s** wall (`22m 29s` compute, `60.66 GB` published), `normal` **32m 44s** wall (`22m 51s` compute, `61.13 GB` published), `rna` **44m 51s** wall (`39m 29s` compute, `11.15 GB` published; 100% hidden behind Wave 2) |
| **Wave 2 (`6x a3-highgpu-2g`, 12x H100, `us-central1-a`)** | All 6 balanced shards succeeded concurrently on first attempt after G4 stockout: `shard_01` **19m 59s** (`15m 14s` compute), `shard_05` **23m 45s** (`19m 46s`), `shard_03` **25m 53s** (`21m 37s`), `shard_02` **27m 14s** (`20m 36s`), `shard_00` **28m 54s** (`22m 53s`), `shard_04` **29m 30s** (`25m 34s`). DeepVariant ran in `1.5–2.5m` per shard; HiPhase and DeepSomatic overlapped. |
| **Wave 3 (`rank_unified` on `a3-highgpu-1g`, 1x H100, `us-central1-a`)** | **62m 04s** total stage wall (`24m 05s` provisioning hunting stocked-out L4s before `96s` H100 allocation + `4m 10s` boot/staging + **`36m 18s` (`2,178.3s`) compute**: `setup_and_transfer` `164.6s` [`18.59 GB`], `gather_small_variants` `9.5s`, `filter_for_evidence` `6.0s` [reused `coding.bed` in `0.015s` + `genes_spans.bed`], `gather_germline_archive` `13.8s`, `sleuth_and_profiler` `72.2s` [overlapped], `gather_sv_and_translocations` `135.2s` [Severus translocation pass `102.6s`], `fusion_reconcile_and_translate` `87.3s`, **`vaxrank_all_five` `1,284.1s` (`21m 24s`)**, **`vaxrank_hla_loh` `455.9s` (`7m 36s`)**) |
| **Verified scientific & QC deliverables** | `42,426` somatic small variants, `8,084,646` phased germline calls, `161` merged somatic SVs (`145` intra-shard + `16` cross-shard BND records forming `8` intact mate pairs), `22` translated RNA fusions (all 6 candidate sources ranked, `unranked_evidence_artifacts: []`); `169` ranked windows (`475,895` epitopes); `3/3` required DIA-MS controls (`AEAATLYGI`, `FIDSEPALV`, `LLESGGREDLTY`) and `5/5` predicted controls recovered; `hla-loh/tumor_board_report.yaml` explicitly masked `156` epitopes across `HLA-B*08:01` and `HLA-C*07:06` (`0` leaks); Parakeet OpenMP CN/LOH in `1.68s` (`purity=1.0`, `ploidy=3.0`, `WGD=true`, `79` segments) and clonality in `1.49s` (`1` cluster); Sleuth QC confirmed `PATIENT_IDENTITY_VERIFIED` (`322` called RNA sites), `SKCM`, and `BRAF`; TMB `14.3 mut/Mb coding`, `SBS7a (54%, cos=0.996)`, HRD `35`; all 8 peptide (`20` constructs) and mRNA (`2` constructs) deliverables plus `sample_report.{yaml,html}` verified. |
| **Pre-`r16` `chr20` smoke validation (`chr20-smoke-v4`, `v0.2.65` + `v6`)** | All 5 stages completed cleanly (`normal` `7m22s`, `tumor` `7m09s`, `rna` `7m57s`, `call_phase_shard_00` on 2x H100 `10m32s`, `rank_unified` compute `3m34s` on `a2-highgpu-2g`) with `correctness_gates.passed == True` (`scope: subset_contigs`), `4` ranked windows, `4,445` epitopes, explicit LOH masking (`0` leaks), and paired DNA/RNA `PATIENT_IDENTITY_VERIFIED`. |
| **Remaining `<60m` follow-ups filed** | (1) [`openvax/magnetar#286`](https://github.com/openvax/magnetar/issues/286): regional GPU-family stockout monotonicity + prewarming/preferring Wave 2's proven GPU family (`~24m` savings); (2) [`openvax/vaxrank#1375`](https://github.com/openvax/vaxrank/issues/1375): `score+self+wt_collect` (`359.2s`) on SV/fusion reference peptides and `--external-input` LOH replay (`455.9s`) (`~20m` savings). |

### 1.12 December 25, 2026 `r14` 6-Shard `ultra` Run (`v0.2.47`) — FAILED / INCOMPLETE (`#259`)

| Field | Value |
|---|---|
| **Run status** | **FAILED / INCOMPLETE** (`call_phase_shard_01` failed on placement before `rank_unified`; no verified ranking endpoint) |
| **Run ID / revision** | `2026-12-25-03h31m13s-pacbio-full-colo829-d8e24e0f68` on `magnetar v0.2.47` (`magnetar-colo829-gdc-v49-pb48-20261224`) |
| **Worker stack** | `runplz==5.25.18`, `clara-parabricks:4.8.0-1`, `vaxrank==3.156.0`, `isovar==2.32.0`, `topiary==6.31.1` |
| **Wave 1 (`n2d-standard-224`, `us-east1-b`)** | `tumor` **36m 49s** (`31.2m` worker, `$5.89`), `normal` **38m 12s** (`32.7m` worker, `$6.14`), `rna` **44m 34s** (`40.8m` worker, `$7.11`); all 3 completed cleanly past `samtools sort` and 8-part GCS composite upload |
| **Wave 2 (`g4-standard-96`, `us-central1-b`, 2x RTX PRO 6000)** | 5 of 6 balanced shards (`00, 02, 03, 04, 05`) completed in **12.4m** each (`741.9–744.1s`): `106.8–113.6s` cross-region normal BAM fetch, **67.2–72.7s** DeepVariant (overlapping tumor BAM fetch), **367.8–396.3s** overlapped CPU HiPhase (44 vCPU) + GPU DeepSomatic (`190.7–372.9s`, 0 OOM, 119 / 318 GiB peak), and **127.8–137.0s** Severus 1.7 + CN bins + translocation sidecar (`1,492–1,902` inter-chromosomal clusters) |
| **Failure & latency root causes (`#259`, fixed in `v0.2.48`)** | (1) `StockoutLedger`'s 900s default TTL expired before Wave 1 ended, burning ~13.5m double-probing dry `us-east1` `g4-standard-96` Flex-Start; (2) a transient `us-central1` `quota status="unknown"` glitch combined with `QuotaBackpressureError` (`self.remaining = quota_blocked`) erased `call_phase_shard_01`'s `us-central1` candidates; (3) `open_prewarm_scopes()` kept Wave 1 CPU workers idling 5m after completion. |

### 1.13 Re-Scored SV & Cross-Shard Translocation Ablation (Step 4A / Step 4C)

Scored with the `v0.2.18+` **SVTYPE-strict** `benchmark_sv_vcf_against_truth` evaluator (`#135`, `#172`, `500 bp` breakpoint slop, requiring matching SV class in addition to breakpoint coordinates) on the December 22–23 COLO829 PacBio HiFi SV callsets against both Valle-Inclan 2022 (`n=68`, `13` inter-chromosomal BNDs) and SMaHT 4-tech (`n=54`, `4` inter-chromosomal BNDs):

| SV Callset | Called SVs | Valle-Inclan 2022 TP / P / R / **F1** | Valle-Inclan BND TP | SMaHT 4-Tech TP / P / R / **F1** | SMaHT BND TP | Notes |
|---|---:|---|---:|---|---:|---|
| Full-genome `Severus` baseline | `141` | `46/68` / `0.326` / `0.677` / **`0.440`** | `5/13` | `48/54` / `0.340` / `0.889` / **`0.492`** | `4/4` | Coordinate-only TP was `48` (Valle-Inclan) / `49` (SMaHT) before `#135` SVTYPE check |
| 6-shard `Severus` (no sidecar) | `130` | `41/68` / `0.315` / `0.603` / **`0.414`** | `0/13` | `42/54` / `0.323` / `0.778` / **`0.457`** | `0/4` | Drops all cross-shard inter-chromosomal translocations |
| **6-shard `Severus` + `±10 kb` translocation sidecar** | `137` | `46/68` / `0.336` / `0.677` / **`0.449`** | `5/13` | `46/54` / `0.336` / `0.852` / **`0.482`** | `4/4` | Recovers full-genome BND recall (`5/13`, `4/4`) with higher BND precision (`0.714` vs `0.625`); sidecar size `8,108 MiB`, 6-shard wall `1,604.4 s`, sidecar merge + Severus `410.7 s` (pre-`#178` sparse phasing subsetting) |
| `miniSV` Tier 1 (`GRCh38`) | `177` | `42/68` / `0.237` / `0.618` / **`0.343`** | `10/13` | `34/54` / `0.192` / `0.630` / **`0.294`** | `4/4` | Higher BND recall (`10/13`), lower overall precision without pangenome filtering |
| `miniSV` Tier 2 (`CHM13+HPRC`) | `0` (**FAILED**) | N/A (build failed) | N/A | N/A (build failed) | N/A | Transient GCE VM DNS outage failed `git clone` for `minigraph`/`hifiasm`/`minisv` (`exit 128`); excluded from accuracy claims |

---

## 2. Historical Completed Benchmarks Summary

Compare the [paired T4 reruns (`docs/archive/colo829-rerun.md`)](archive/colo829-rerun.md) and the [two-H100 DeepSomatic rerun (`docs/archive/colo829-h100.md`)](archive/colo829-h100.md) alongside the original `v7` baseline below:

| Benchmark | Date (UTC) | Status | Verified Elapsed (First Download -> Verified Output) | Hardware / GPUs | Parabricks / Vaxrank | Estimated On-Demand Cost |
|---|---|---|---|---|---|---:|
| **`colo829_3node_fast_v7`** | 2026-12-18 | Completed | `6h 19m 29s` (audit); `6h 21m 25s` (GCS) | 176-vCPU C3 + 2x 4-T4 N1 (`8x T4`) | `4.6.0-1` / `3.134.0` | `$97.61` window (`$123.40` session) |
| **Dec 19 T4 rerun (streaming)** | 2026-12-19 | Completed | `4h 37m 58s` | Managed `runplz` T4 workers | `4.6.0-1` / `3.134.0` | See [`archive/colo829-rerun.md`](archive/colo829-rerun.md) |
| **Dec 20 two-H100 rerun** | 2026-12-20 | Completed | `4h 07m 57s` (incl. 1 rank retry) | `a3-highgpu-2g` (`2x H100`) for DeepSomatic + T4 workers | `4.6.0-1` / `3.134.0` | See [`archive/colo829-h100.md`](archive/colo829-h100.md) |
| **Dec 23 `r13` 4-shard `ultra`** | 2026-12-23 | **Failed** | Failed at `136m 04s` (no verified endpoint) | 4-shard `ultra` + `rank_unified` | `4.8.0-1` / `3.140.1` | Incomplete |
| **Dec 25 `r14` 6-shard `ultra`** | 2026-12-25 | **Failed** | Failed at `55m 35s` (`shard_01` `#259`) | 3x `n2d-standard-224` + 5/6 `g4-standard-96` | `4.8.0-1` / `3.156.0` | Incomplete |
| **Dec 28 `r16` 6-shard `auto`/`ultra`** | 2026-12-28 | **Completed** | **`1h 54m`** reads → report (`2h 07m` submit) | 3x `n2d-standard-224` + 6x `a3-highgpu-2g` + 1x `a3-highgpu-1g` | `4.8.0-1` / `3.161.13` | `$49.56` (SNVs/indels + SVs + fusions + HLA + constructs; `3/5` DIA-MS) |
| **Dec 29 `r21` 6-shard `auto`/`ultra`** | 2026-12-29 | **Completed** | **`1h 21m`** reads → report (`1h 31m` submit) | 3x `n2d-standard-224` + 5x `a3-highgpu-2g` + 1x `g4-standard-48` + 1x `a3-highgpu-1g` | `4.8.0-1` / `3.165.0` | `$40.61` (SNVs/indels + SVs + fusions + HLA + constructs; `5/5` DIA-MS, `5/5` HLA intact) |
| **Dec 29 `r22` 6-shard `auto`/`ultra` (CRAM v3.1 + Parquet v2)** | 2026-12-29 | **Completed** | **`1h 29m`** reads → report (`1h 33m` submit) | 3x `n2d-standard-224` + 4x `a3-highgpu-2g` + 2x `a3-highgpu-1g` + 1x `a3-highgpu-1g` | `4.8.0-1` / `4.0.0` | `$35.60` (SNVs/indels + SVs + fusions + HLA + constructs; `5/5` DIA-MS, `5/5` HLA intact) |
| **Dec 30 `r23` 6-shard `auto`/`ultra` (Blackwell + prestage)** | 2026-12-30 | **Completed** | **`1h 03m 16s`** reads → report (`1h 07m 20s` submit) | 3x `n2d-standard-224` + 6x `g4-standard-96` + 1x `g4-standard-48` | `4.8.0-1` / `4.0.2` | `$26.63` (SNVs/indels + SVs + fusions + HLA + constructs; `5/5` DIA-MS, `5/5` HLA intact) |
| **Dec 30 `r24` 6-shard `auto`/`ultra` (`vaxrank 4.0.4` + `#316` reap)** | 2026-12-30 | **Completed** | **`1h 01m 28s`** reads → report (`1h 04m 40s` submit) | 3x `n2d-standard-224` + 5x `g4-standard-96` + 2x `g4-standard-48` | `4.8.0-1` / `4.0.4` | `$33.53` incl. leaked `shard_00` VM (SNVs/indels + SVs + fusions + HLA + constructs; `5/5` DIA-MS, `5/5` HLA intact; `49.52 GB` scratch auto-reaped) |
| **Dec 30 `r25b` 6-shard `auto`/`ultra` (`spearfish` + `v0.3.11`)** | 2026-12-30 | **Failed** | Failed in Wave 3 (`isovar#1115`; W1+2 `43m 36s`) | 3x `n2d-standard-224` + 6x `g4-standard-96` + 1x `g4-standard-48` | `4.8.0-1` / `4.0.5` | Incomplete (`isovar 2.39.16` crash, fixed in `2.39.20`) |
| **Dec 30 `r26` 6-shard `auto`/`ultra` (`spearfish` + `#327` egress guard)** | 2026-12-30 | **Completed** | **`1h 16m 26s`** reads → report (`1h 20m 44s` submit) | 3x `n2d-standard-224` + 5x `a3-highgpu-2g` + 1x `a3-highgpu-1g` + 1x `g4-standard-48` | `4.8.0-1` / `4.0.5` | `$38.42` (SNVs/indels + SVs + fusions + HLA + constructs; `5/5` DIA-MS, `5/5` HLA intact; `49.52 GB` scratch auto-reaped) |

---

## 3. Historical Baseline: `colo829_3node_fast_v7` (December 18, 2026)

Preserved verbatim from the original `v7` benchmark record. The [cost estimate](#estimated-gcp-cost) covers VM allocation windows; the [stage timings](#stage-timings) measure individual tasks, some of which ran concurrently.

### Benchmark Dataset & Zero-Cheat Reset Protocol (`v7`)

All inputs were pulled fresh from `gs://igi-cell-line-genomics` (SMaHT UW PacBio Revio SPRQ HiFi WGS + PacBio Kinnex FLNC RNA; `125.1 GiB` total) and **reverted back to unaligned reads** via `samtools reset -O bam,level=0 --no-PG | samtools fastq -T MM,ML,Mm,Ml` so alignment, sorting, phasing, variant calling, SV calling, RNA quantification, and downstream OpenVax ranking ran end-to-end from unaligned sequences while preserving 5mC/6mA methylation tags:

| Assay (Fresh `v7` Alignment QC via Rust `cramino`) | Reads | Yield | Mean Cov | Read N50 | Mapped | Median Identity |
|---|---:|---:|---:|---:|---:|---:|
| **`COLO829BL` Normal PacBio HiFi WGS** | `9.14 M` | `131.23 Gb` | `42.34x` | `16,828 bp` | `99.85%` | `99.79%` |
| **`COLO829` Tumor PacBio HiFi WGS** | `8.12 M` | `127.48 Gb` | `41.13x` | `17,177 bp` | `99.99%` | `99.79%` |
| **`COLO829` Tumor PacBio Kinnex FLNC RNA** | `17.17 M` | `34.95 Gb` | `11.28x` | `2,123 bp` | `100.00%` | `99.88%` |

Cohort cross-modality validation additionally incorporated:
- **ONT R10.4.1 WGS** somatic SNVs (`wf-somatic-snv` / ClairS) and SVs (`wf-somatic-sv`),
- **Broad CCLE Illumina bulk RNA CRAM** (`COLO829_SRR8615617_STAR.cram`, decoded CRAM-natively),
- **`COLO829BLT50` 1:49 dilution** (**2% tumor / 98% normal LCL** PacBio Kinnex FLNC RNA),
- **`COLO829BL` matched-normal EBV-LCL** PacBio Kinnex FLNC RNA control.

### Hardware, cost and stage timings (`colo829_3node_fast_v7`)

The three VMs in `us-east1` used eight T4 GPUs in total and exchanged data over the VPC. CPU-D used local NVMe storage in RAID 0.

- **`CPU-D`**: `c3-standard-176-lssd` (176 Sapphire Rapids vCPUs, 704 GiB RAM) — deleted immediately after Wave 3.
- **`GPU-D`**: `n1-highmem-64` + **4x NVIDIA Tesla T4** (64 vCPU, 416 GiB RAM, Turing SM75) — deleted immediately after `DeepSomatic`.
- **`GPU-C`**: `n1-highmem-96` + **4x NVIDIA Tesla T4** (96 vCPU, 624 GiB RAM) — deleted immediately after Wave 4.

### Estimated GCP cost

At on-demand list prices, we estimate **$97.61 for the v7 window** and
**$123.40 for the full three-VM session**. The session includes $25.79 for
setup and earlier attempts on these machines. Both estimates include retries, idle time and overlapping
cohort work. Neither isolates the incremental cost of a single successful run.

| VM | Create -> delete request (EST) | USD/hour | Full session | From v7 launch |
| --- | --- | ---: | ---: | ---: |
| CPU-D | 20:48:13 -> 00:07:58 | 10.2324 | $34.07 | $22.88 |
| GPU-D | 20:46:10 -> 03:02:01 | 5.4186 | $33.94 | $27.83 |
| GPU-C | 20:44:10 -> 04:18:44 | 7.3114 | $55.39 | $46.90 |
| **Total** | | | **$123.40** | **$97.61** |

Local `gcloud` logs place the first v7 worker launch at 21:53:50 EST on
December 17, 2026. Each column uses the time from its own start (VM creation
request or v7 launch) until that VM's deletion request on December 18.
Rates use [Compute Engine machine prices](https://cloud.google.com/products/compute/pricing/general-purpose),
[$0.35 per T4-hour](https://cloud.google.com/products/compute/gpus-pricing?hl=en)
and [provisioned disk prices](https://cloud.google.com/compute/disks-image-pricing).
Estimates exclude credits, discounts, taxes, object storage and network fees.

### Elapsed time

**6 h 19 min 29 s from first download through the recorded audit.**
The three primary tables were available together in GCS after
**6 h 21 min 25 s**. These are historical v7 times on December 18, 2026.
They include stalls, failed attempts and recovery on the custom workers.
They exclude setup and the 29.3-second preflight.

| UTC | Elapsed from first download | Evidence |
|---|---:|---|
| 02:54:24 | 0:00:00 | `logs/cpu_d_master.log` starts all three transfers |
| 04:03:20 | 1:08:56 | `logs/gpu_d_master.log` starts the partitioned DeepSomatic attempt |
| 05:30:35 | 2:36:11 | The first attempt fails |
| 05:33:23 -> 07:59:47 | 2:38:59 -> 5:05:23 | Successful single-process Parabricks start and end in `stage_pbrun_deepsomatic_4gpu_nopart.log` |
| 09:06:38 | 6:12:14 | Primary ranked CSV modification time in the archived summaries |
| 09:13:53 | 6:19:29 | `benchmark/speedtest_audit_summary.json` modification time in the same archive |
| 09:14:33 -> 09:15:49 | 6:20:09 -> 6:21:25 | GCS object timestamps for Isovar, Topiary (09:15:09) and Vaxrank ranked tables |
| 09:16:21 | 6:21:57 | GCS timestamp of the second HLA condition's PDF |

### Stage timings

| Wave | Stage | Node | Tool / Key Flags | Measured Wall-Clock | Peak RAM / Notes |
|---|---|---|---|---:|---|
| 0 | Preflight + 5mC check + `gencode.v44.junc.bed` | `CPU-D` | `magnetar preflight` (4 MB GCS range read) | **29.3 s** | Fail-fast header & `MM`/`ML` check |
| 0 | Parallel 125.1 GiB GCS download (3 BAMs) | `CPU-D` | `gcloud storage cp` (100 Gbps NIC) | **70.8 s** | `1.77 GiB/s` aggregate (`rna` 13.7 s, `norm` 64.7 s, `tum` 70.8 s) |
| 1 | Normal HiFi WGS reset + 8-way align + sort | `CPU-D` | `samtools reset -O bam,level=0 \| minimap2 -y -Y --MD --eqx --secondary=no -r 500,500 -z 400,50` | **33.2 min** (`1,994.5 s`) | Mapping `24.8 min` + sort/merge `8.4 min`; `22.6 GB`/shard |
| 1 | Normal WGS QC | `CPU-D` | Rust `cramino` | **76.8 s** | `42.34x`, `99.79%` median identity |
| 1 | Tumor HiFi WGS reset + 8-way align + sort | `CPU-D` | Same streaming zero-uBAM 8x20t pipeline | **32.2 min** (`1,929.5 s`) | Mapping `20.9 min` + sort/merge `11.3 min` |
| 1 | Tumor WGS QC | `CPU-D` | Rust `cramino` | **97.7 s** | `41.13x`, `99.79%` median identity |
| 1 | Kinnex RNA reset + 8-way splice align + FIFO TEE | `CPU-D` | `minimap2 -ax splice:hq -uf --junc-bed -G 500k` -> coord + collated BAM | **24.1 min** (`1,445.0 s`) | Zero-extra-pass TEE for `oarfish` + `pbfusion` + `isovar` |
| 1 | RNA QC + Fusions + Transcript Quant | `CPU-D` | Rust `cramino` + Rust `pbfusion 0.6` + Rust `oarfish 0.14 --genome-alignments` | **5.4 min** (`12.2 s + 60.8 s + 253.7 s`) | `17.17M` FLNC reads quantified |
| 2 | Early Holistic Sleuth QC (RNA) | `GPU-C` | `magnetar sleuth` + `pirlygenes 6.5.0` | **8.5 s** | **`PASS`** (`SKCM`, `CELL_LINE_PURE_PROFILE`: immune `0.69`, stromal `1.44`, MHC-I/APM `6.55`) |
| 2 | Germline SNV/Indel Calling (42x Normal) | `GPU-C` | Clara Parabricks 4.6 `pbrun deepvariant --mode pacbio` (4x T4) | **33.9 min** (`2,031.9 s`) | `5,394,717` variants (`125 MB` `.vcf.gz`) |
| 2 | **Somatic SNV/Indel Calling (41x/42x T/N)** | **`GPU-D`** | Clara Parabricks 4.6 `pbrun deepsomatic --mode pacbio --num-gpus 4` (single-proc, `-L chr1..chrY`) | **146.4 min** (`8,784 s`) | `42,410` WGS PASS calls; `104–217 GiB` RAM used |
| 3 | Joint Germline Phasing + T/N Haplotagging | `CPU-D` | Rust `hiphase --threads 160 --io-threads 32` | **22.8 min** (`1,370.3 s`) | **`97.82%` het variants phased** (`2.95M/3.02M`), block NG50 `657.5 kb`, max block `18.38 Mb` |
| 3 | Haplotype-Resolved Somatic SV Calling | `CPU-D` | `Severus 1.7 --threads 160 --output-LOH` | **13.0 min** (`777.2 s`) | `164` PASS somatic SVs (`DEL/DUP/INV/INS/BND`) |
| 4 | Coding Exon `±25 bp` & Germline `±10 kb` Prefilter | `GPU-C` | `bcftools` + `magnetar.postprocess` | **12.8 s** (`1.27 s + 11.54 s`) | `42,410 -> 480` coding somatic; `5.39M -> 1,132` phased germline (`1` somatic overlap dropped) |
| 4 | **`vaxrank 3.134` + `isovar 2.8.1` + `topiary 6.18` + `mhcflurry 2.5.44`** | `GPU-C` | Dual-GPU parallel (`all5` on GPU0, `HLA-LOH` on GPU1) | **45.8 min** (`2,750.1 s` `all5`; `2,563.8 s` LOH) | `209` ranked vaccine windows, `20` peptide + `2` mRNA constructs, tumor board dossier, PDF |
| 4 | Final Sleuth + Truth + 2-of-2 Consensus + DIA-MS Audit | `GPU-C` | `magnetar.sleuth` + `compare` + `consensus` | **6.2 s** | Verdict **`PASS`** (`BRAF` detected, `SKCM` confirmed) |
| 4 | Curated Zero-Bloat Bucket Publish | `GPU-C` | `magnetar.publish.ArtifactPublisher` | **~15 s** | **`895.5 MB` curated artifacts** published (0 BAMs/FASTQs; >99.6% storage reduction vs ~250 GB scratch) |

---

## 4. Historical `v7` Accuracy, Multi-Modality Consensus & DIA-MS Validation

### Somatic SNVs/Indels (PacBio `DeepSomatic` + ONT `ClairS` vs SMaHT DAC Truth)

- **Full WGS `DeepSomatic PASS` (`42,410` calls) vs `SMaHT DAC` (`1,003` VEP consensus calls)**: **`849 / 1,003` (`84.65%`) recall** (the SMaHT VEP file includes UTR, intronic, and non-coding transcripts alongside CDS).
- **Strict `CDS ± 25 bp` (`gencode_v44_coding_exons_pad25.bed`) Cross-Platform Consensus**:

| Callset (`CDS ± 25 bp`) | Called | TP vs SMaHT | Precision | Notes |
|---|---:|---:|---:|---|
| Fresh PacBio SPRQ `pbrun deepsomatic` | `480` | `335` | `0.698` | `209` ranked vaccine windows; 100% top-6 match with SMaHT |
| ONT R10.4.1 `wf-somatic-snv` (`ClairS`) | `470` | `339` | `0.721` | `90.2%` PacBio-ONT concordance (`433` shared) |
| **`magnetar consensus` 2-of-2 (PacBio ∩ ONT)** | **`433`** | **`328`** | **`0.758` (`+6.0 pts`)** | Eliminates single-platform homopolymer/strand FPs |

### Somatic Structural Variants (`v7`: `Severus 1.7` + ONT `wf-somatic-sv` -> `magnetar` 2-of-2 Consensus)

| SV Callset | Calls | SMaHT Paulin/Paz v2 (54) TP / P / R / **F1** | Hartwig 2022 (134) TP / **P** / F1 |
|---|---:|---|---|
| Fresh PacBio SPRQ `Severus 1.7 PASS` | `164` | `41` / `0.250` / **`0.759`** / `0.376` | `44` / `0.268` / `0.295` |
| ONT R10.4.1 `wf-somatic-sv PASS` | `100` | `34` / `0.340` / `0.630` / `0.442` | `48` / `0.480` / `0.410` |
| **`magnetar consensus` 2-of-2 (PacBio ∩ ONT)** | **`50`** | **`30` / `0.600` / `0.556` / `0.577` (`+20.1 F1 pts`)** | **`35` / `0.700` / `0.380`** |

### Multi-Library RNA Complementarity (`isovar 2.8.1` across 4 `DONOR_COLO829` Libraries)

| RNA Library | Mode | Runtime | RNA-Supported Mutant Proteins | Passing All Filters | Notes |
|---|---|---:|---:|---:|---|
| `COLO829` PacBio Kinnex (`17.24M` FLNC) | BAM | `1,020.6 s` | `168` | `95` | `+40` PacBio-only over Illumina |
| `COLO829` Broad CCLE Illumina STAR | **CRAM-native** | `407.8 s` | `141` | `83` | `+13` Illumina-only over PacBio (`128` shared, `181` union) |
| **Pooled `PacBio + Illumina CRAM`** | `--rna-combine-alignment-files` | `2,896.6 s` | **`183` (`+2` over union)** | **`104` (`+9` vs PB, `+21` vs ILMN)** | Joint read-depth rescue across technologies |
| `COLO829BLT50` (**2% tumor / 98% LCL**) | BAM | `221.9 s` | **`98`** | `49` | `98/98` (100%) overlap with pure COLO829 |
| `COLO829BL` Matched Normal EBV-LCL | BAM | `152.7 s` | `14` | `3` | Multiplexed Kinnex barcode carryover on ultra-high-expressed `CDKN2A`/`SF3B1` -> motivated `--normal-bam` (`openvax/isovar#851`) |

### Biognosys DIA-MS Immunopeptidomics Recovery & Stock-Specific HLA LOH (`v7`)

The historical whole-file search included metadata and predicted proteins. A [column-level recheck](archive/colo829-rerun.md) of the archived v7 PacBio tables found three of the five benchmark peptides in the Isovar protein sequences and as exact Topiary peptides. All five appeared in predicted effects. The other cohort tables require separate checks before making a recovery claim.

In `vaxrank 3.134.0`'s ranked vaccine windows (`ranked_candidates.csv`):

| Run | Top-6 Candidates (Fresh PacBio `v7` vs 4-Tech `SMaHT`) | `SF3B1` (`AEAATLYGI`) | `NOMO2` (`FIDSEPALV`) | `EPHB4` (`LLESGGREDLTY`) |
|---|---|---:|---:|---:|
| **Fresh `v7` PacBio (`all5` alleles)** | `#1 CDKN2A (348.6)`, `#2 SF3B1 (284.7)`, `#3 NOMO2 (275.9)`, `#4 ARHGAP5`, `#5 CMSS1`, `#6 PJA1` | **Rank #2** | **Rank #3** | Rank #25 |
| **Fresh `v7` PacBio (`HLA-LOH`: `B*08:01`, `C*07:06` lost)** | **`#1 SF3B1 (284.6)`**, **`#2 NOMO2 (237.3)`**, `#3 CDKN2A (193.1)`, `#4 PJA1`, `#5 DCP1B`, `#6 CMSS1` | **Rank #1** | **Rank #2** | Rank #27 |
| **4-Tech `SMaHT` Kinnex (`all5` alleles)** | Identical Top-6 & scores to Fresh `v7` PacBio | **Rank #2** | **Rank #3** | Rank #26 |
| **4-Tech `SMaHT` Kinnex (`HLA-LOH`)** | Identical Top-6 & scores to Fresh `v7` PacBio | **Rank #1** | **Rank #2** | Rank #28 |
| **Broad CCLE Illumina STAR CRAM (CRAM-native)** | `#1 CDKN2A`, `#2 ARHGAP5`, **`#3 SF3B1`**, `#4 FZD7`, `#5 NUDT14`, `#6 SMG5` | **Rank #3** | **Rank #10** | Rank #33 |
| **`COLO829BLT50` (2% tumor / 98% normal LCL)** | `#1 CDKN2A`, **`#2 NOMO2`**, **`#3 SF3B1`**, `#4 ARHGAP5`, `#5 ZNF629`, `#6 CMSS1` | **Rank #3** | **Rank #2** | Rank #38 |

---

## 5. Engineering Plan & Production Pitfalls Resolved

See the [under-one-hour plan](archive/colo829-speed-plan.md) for the stage-level budget and hardware comparisons. Key production pitfalls caught live and resolved in `magnetar` (`v0.2.17`–`v0.2.25`):

1. **Parabricks `--run-partition` OOM & CLI flags**: Single-process `pbrun deepsomatic --mode pacbio` avoids `--run-partition` host RAM duplication and supports `-L` intervals cleanly (`#146`).
2. **WGS germline VCF scaling & multiallelic overlap handling ([`openvax/varcode#889`](https://github.com/openvax/varcode/issues/889))**: `prefilter_germline_near_somatic` splits multiallelic germline sites per-ALT so independent germline alleles are preserved when one ALT overlaps a somatic allele (`#131`).
3. **Severus `REF=N` insertions & megabase SVs**: `sanitize_sv_vcf_for_varcode` rewrites symbolic/N-ref records cleanly for downstream annotation without dropping SVs silently.
4. **PacBio SPRQ Fiber-seq methylation tags**: `samtools reset -O bam,level=0 | samtools fastq -T MM,ML,Mm,Ml | minimap2 -y | hiphase` preserves `MM`/`ML`/`HP` tags; use `pb-CpG-tools` for PacBio Fiber-seq and `modkit` for ONT.
5. **Vaxrank assembly contracts (`#180`–`#184`)**: `assemble_vaxrank_inputs` now emits `vaxrank_input_manifest.json` (`--input-manifest`) when direct VCF/BAM inputs coexist with translated fusion tables, omits `--cancer-type` alongside `--bam` or `--gene-expression`, separates raw `pbfusion` breakpoint BEDs from translated fusions, and selects translated STAR-Fusion `coding_effect` tables without sibling double-counting.
