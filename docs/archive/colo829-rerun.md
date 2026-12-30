# COLO829 on separate runplz workers

For the next experiment, see [COLO829 with two H100s and one Isovar extraction](colo829-h100.md).

The December 18 run took **4 h 42 min 06 s** from first fetch to
verified delivery of both rankings. The complete
local audit finished at 4 h 40 min 35 s and the final publication receipt
was timestamped at 4 h 40 min 49 s. From submission through confirmation
the run took 4 h 44 min 40 s. The [December 19 run](#second-run) took
4 h 37 min 58 s from first fetch to delivery. Both missed the one-hour target.

Both HLA conditions reproduced **all 209 candidate windows in order**
from v7. The cell-line QC verdict changed to WARN. A column-specific
audit also corrects the earlier peptide recovery claim.

## What ran

The [paired benchmark](../colo829-recipe.md) started on December 18, 2026.
It used the same COLO829 tumor, COLO829BL normal and bulk Kinnex FLNC
libraries as [v7](../benchmarks.md). The three generation-pinned source
objects totaled 133,317,801,883 bytes (124.16 GiB). After reset,
the worker counted 8,123,376 tumor reads, 9,151,893 normal reads and
17,175,291 RNA reads. All 34,450,560 reads had one primary output
alignment record, including unmapped reads. The mapped fractions were
99.99%, 99.85% and 100.00% respectively, rounded to two decimal places.

A100 and L4 requests failed for lack of capacity in the attempted
placements. The run used T4s and full downloads. The [streaming
option](../colo829-recipe.md#overlap-transfer-and-mapping) was tested on
a small fixture. Its effect on full runtime remains unknown.

The driver used runplz 5.7.0 sources and workers used 5.6.0. The
[original submission](https://github.com/openvax/magnetar/pull/35)
failed when all three permitted zones rejected the first DeepSomatic
request. Other workers finished. The same shape became available after
about 75 seconds. We continued the same named run from verified
publications and kept the failed submission separately. No alignment
or callset came from a previous run. This measured a recovered workflow
with manual intervention. [Delivery handling](https://github.com/openvax/magnetar/pull/49)
has since changed.

## Where time went

All times are UTC across midnight. The first and last columns of
timestamps cover submission through driver confirmation, including
provisioning, transfer, verification and teardown. Different rows
overlap. The fusion check used a verified copy of the completed RNA
alignment before the first worker finished publishing.

| Stage | Submitted | Worker ready | Local output ready | Driver confirmed |
|---|---|---|---|---|
| Tumor alignment | 22:25:42 | 22:36:03 | 23:06:02 | 23:18:35 |
| Normal alignment | 22:25:42 | 22:36:03 | 23:07:20 | 23:20:05 |
| RNA alignment and expression | 22:25:42 | 22:30:27 | 23:53:38 | 23:57:46 |
| DeepVariant | 23:20:05 | 23:33:59 | 00:07:40 | 00:10:34 |
| DeepSomatic retry | 23:21:51 | 23:44:37 | 02:04:30 | 02:06:08 |
| Corrected fusion analysis | 23:50:33 | 23:54:27 | 23:59:39 | 00:00:55 |
| Joint HiPhase and Severus | 00:11:01 | 00:32:17 | 01:10:28 | 01:12:47 |
| Ranking and audit | 02:06:23 | 02:22:46 | 03:08:52 | 03:10:23 |

DeepVariant took 33 min 26 s and DeepSomatic took 2 h 19 min 46 s
between invocation and the next command. HiPhase took 25 min 15 s
including indexing. Severus took 12 min 56 s. Phasing and the RNA
branch both finished before the somatic calls reached ranking.

The two DNA alignments ran simultaneously on separate 176-vCPU C3
machines. It took another 11–13 minutes per worker between local output
and confirmation. Each consumer fetched a fresh copy of the required
BAMs. The phase worker spent 17 min 46 s preparing inputs, including
checksums. Keep random-access data close to the consumer and compare
[parallel verified downloads](https://github.com/pirl-unc/runplz/issues/308)
with reuse of the same worker. [Capacity handling](https://github.com/pirl-unc/runplz/issues/309)
should distinguish a rejected request from a job that may have executed.

## What matched

| Measurement | v7 | Rerun |
|---|---:|---:|
| DeepSomatic PASS | 42,410 | 42,413 |
| HiPhase summary variants | 5,394,717 | 5,394,577 |
| Heterozygous variants phased | 97.82% | 97.83% |
| Phase block NG50 | 657,516 bp | 657,516 bp |
| Longest phase block | 18,378,835 bp | 18,378,835 bp |
| Severus PASS records | 164 | 164 |
| Coding somatic variants | 480 | 480 |
| Nearby germline context | 1,132 | 1,132 |
| Ranked windows per condition | 209 | 209 |
| Cell-line QC verdict | PASS | WARN |

Both runs used Vaxrank 3.134.0, Isovar 2.8.1 and Topiary 6.18.0.
The rerun used MHCflurry 2.5.45, compared with 2.5.44 in the v7 report.
This paired rerun did not repeat the wider ONT cohort or SMaHT truth
comparisons.

The first input fetch was at 22:28:16.909 UTC. The two ranking
commands started together at 02:23:19. Each produced 20 peptide
designs, two mRNA designs, a dossier and a PDF. Matching the source
identifier and amino acid sequence at every rank gave 209/209 for
each condition. The largest absolute difference in combined scores was
below 0.0018. SF3B1 and NOMO2 ranked second and third with all five
alleles and first and second with the HLA-LOH settings.

The rerun DeepVariant VCF contained 5,395,859 PASS and 2,745,533
RefCall records. Compare the same processing step across runs. The
historical germline figure comes from the HiPhase summary. HiPhase
reported a switch to local realignment on 105 blocks. Severus emitted
a NumPy empty-slice warning while clustering unmapped insertions.
Counts alone cannot establish call identity or precision.

Parabricks DeepSomatic 4.6.0-1 used both genomes. Its output had one
sample column, with positive tumor depth and reference and alternate
allele depths for every PASS record. There were no matched-normal
sample counts in this VCF. Both rankings used fixed purity 1.0.
This bulk comparison cannot test [single-cell expression or clone
prevalence](../clonality.md).

The archived v7 pbfusion BED contained only a header. The original
rerun also produced a BED despite worker panics. For the [corrected
fusion analysis](https://github.com/openvax/magnetar/pull/48), the
worker reconstructed 77,059 supplementary tags from observed partners.
It accepted 38,031 split-read groups and excluded 144 groups (401
records) solely from a fusion-specific copy. All 51 reported breakpoint
groups had MEDIUM scores. They need independent confirmation. Ranking
used the original BAM.

## Two QC checks that changed the interpretation

**Peptide evidence.** In both the archived v7 and new all-five files,
three of the five Biognosys targets were present in the Isovar
`protein_sequence` column and matched the Topiary `peptide` column
exactly. These were AEAATLYGI, FIDSEPALV and LLESGGREDLTY. Each matched
seven of the 248,710 prediction rows. The other two, AELLLLHGGA and
AELLLLHGGAQL, appeared in CDKN2A predicted effects and Topiary metadata.
Neither appeared as an exact prediction. A whole-file substring search
conflates these types of evidence. The archived inputs and the new
outputs were checked separately.

**Cell-line marker warning.** Both runs confirmed SKCM and detected
BRAF. We replayed both expression tables with the code immediately
before [#20](https://github.com/openvax/magnetar/pull/20) and with the
benchmark code. The old whole-panel average reproduced PASS on both
tables (immune 0.69 and stromal 1.44). Averaging the strongest six
markers gave WARN on both tables (1.27 and 3.00). The cell-line cutoff
remained 2.5. The new result held with both pirlygenes 6.5.0 and 6.5.2.
This isolates a scoring change. A marker score alone cannot diagnose
contamination or measure purity.

## Device use and cost

Utilization is the mean of ten-second nvidia-smi samples across all
devices, from first to last observed GPU memory use. The zero column
counts samples with zero device utilization. These measurements do
not show kernel occupancy, host RSS or the cause of idle time.

| Stage | GPUs | Mean utilization | Zero | At least 90% | Peak per device |
|---|---|---:|---:|---:|---:|
| DeepVariant | 4 T4 | 44.3% | 28.0% | 6.6% | 2,643 MiB |
| DeepSomatic | 4 T4 | 27.9% | 61.2% | 6.2% | 2,985 MiB |
| Concurrent ranking | 2 T4 | 0.7% | 94.6% | 0.6% | 1,507 MiB |

On one slow interval the somatic process averaged roughly 55 CPU
cores since startup, with about 205 GiB RSS at the sample. Faster GPUs
alone have no demonstrated path to the [one-hour target](colo829-speed-plan.md).
Measure host preprocessing, device queues, transfers, and the long
tail of genomic regions before selecting hardware.

Ranking used [one GPU per condition](https://github.com/openvax/magnetar/pull/50).
CUDA batch calibration first appeared 17 minutes after the commands
started. After joining both Isovar tables by variant, only the ordering
of IDs in two gene-list columns differed. [Test shared CPU extraction](https://github.com/openvax/magnetar/issues/51)
and delayed accelerator allocation. Ten-second samples can miss short
prediction bursts.

The estimated **$56.11** covers the sum of nine VM lifetimes, using
GCE insert start through deletion completion and rounded on-demand
prices in us-east1, including a 1,000 GB SSD per machine. It includes
the probe ($0.77), three alignment workers ($21.39), germline and
somatic callers ($21.01), corrected fusion run ($0.58), phasing and
Severus ($9.34), and ranking ($3.03). Line items are rounded. Nine
other attempted placements never allocated machines. This estimate
excludes object storage, network fees, credits, taxes and discounts.
The [v7 estimate](../benchmarks.md#estimated-gcp-cost) has a different
billing window and includes other cohort work.

Sources for the rates include [machine prices](https://cloud.google.com/products/compute/pricing/general-purpose),
[T4 pricing](https://cloud.google.com/compute/gpus-pricing?hl=en) and
[disk pricing](https://cloud.google.com/compute/disks-image-pricing).
After checking all 109 object versions and sizes, we removed the
temporary alignments and indexes, including the backup pair. We
rechecked the remaining 101 objects and verified that no benchmark
VM or disk remained. The result prefix contains 1.33 GB.

## Second run

On December 19 the same 34,450,560 primary reads took **4 h 37 min 58 s**
from first fetch to driver confirmation, including capacity delays and a
DeepVariant retry. The two dates used the same worker shapes. No A100 or
L4 placement succeeded on either date.

Work runs from worker readiness to local output, including postprocessing.
Elapsed runs from successful submission to driver confirmation, including
setup, staging, verification and teardown. Overlapping rows cannot be summed.
All durations below use hours, minutes and seconds.

| Stage | Machine | Dec 18 work | Dec 19 work | Dec 19 elapsed |
|---|---|---:|---:|---:|
| Normal alignment and QC | c3-standard-176 | 0:31:18 | 0:34:25 | 0:51:09 |
| Tumor alignment and QC | c3-standard-176 | 0:29:59 | 0:32:04 | 0:48:40 |
| Kinnex RNA, expression and fusions | n2-standard-64 | 1:23:11 | 1:22:29 | 1:29:53 |
| DeepVariant and VCF checks | n1-highmem-96, 4 T4 | 0:33:40 | 0:32:46 | 0:43:41 |
| DeepSomatic and VCF checks | n1-highmem-64, 4 T4 | 2:19:53 | 2:19:32 | 2:38:28 |
| HiPhase and Severus | c3-standard-176 | 0:38:11 | 0:37:39 | 0:48:27 |
| Both rankings and audit | n1-highmem-32, 2 T4 | 0:46:06 | 0:45:55 | 1:03:00 |

The second run streamed inputs. The first needed a separate fusion correction.
Differences in placement delays and recovery also affect these times.
The full second run cost an estimated $54.04 for compute and disks, including
the probe and the failed attempt. Both dates produced identical germline
and somatic VCF records after headers and matched all 209 ranked candidates
and scores in both conditions.

The December 19 Parabricks 4.6.0-1 commands alone took 32 min 32 s
for DeepVariant and 2 h 19 min 24 s for DeepSomatic. Container memory
peaked at 318.93 GiB and 236.13 GiB respectively. On the first attempt
three DeepVariant processes received SIGKILL under a 310 GiB cap. No
kernel OOM record was available. The retry used the same alignment, image,
arguments and machine type with a 560 GiB cap. It recorded no OOM kills.
Sampled anonymous memory alone reached 316.94 GiB. See the
[caller memory settings](../colo829-recipe.md#inspect-caller-memory).

### Timing across different machines

The largest observed difference was in Kinnex RNA. The
[v7 measurements](../benchmarks.md)
used a 176-vCPU C3 with local SSDs for all alignments. The December 19
run used separate workers with persistent SSDs. Times below end with
the indexed coordinate BAM, before QC and expression analysis.

| Work | v7 machine | v7 time | December 19 machine | December 19 time |
|---|---|---:|---|---:|
| Normal WGS | c3-standard-176-lssd | 33m 15s | c3-standard-176 | 32m 43s |
| Tumor WGS | c3-standard-176-lssd | 32m 10s | c3-standard-176 | 30m 27s |
| Kinnex RNA | c3-standard-176-lssd | 24m 05s | n2-standard-64 | 1h 08m 25s |

The v7 workers used local reads and prepared reference indexes. The
December 19 intervals start at minimap2 index creation and include
streaming the reads. The earlier RNA worker also collated reads while
mapping. These are observations of two configurations. They cannot
isolate CPU, disk or streaming effects.

Ranking took 45m 50s for the slower of two concurrent v7 passes on
n1-highmem-96 with four T4s, of which two were used for scoring. On
n1-highmem-32 with two T4s, both passes and the audit took 45m 55s
on December 19. Versions and audit scope differed. The smaller worker
reproduced all 209 candidate windows in order in both conditions.

## Matched DeepVariant comparison

On December 20 UTC we regenerated the COLO829BL normal alignment from
the same source generation, verified 9,151,893 primary records and shared
that one indexed BAM among four workers in us-east1-d. The alignment
took 51 min 10 s through verified delivery. All alignment QC metrics
matched the previous run, although the compressed BAM checksum changed.
This comparison isolates germline calling. It does not change the
end-to-end record.

Every worker used four T4s, one stream per GPU, the same reference and
the same Parabricks 4.6.0-1 image digest. Each configuration ran once.
Setup includes placement, boot, downloads and verification. Caller time
runs from Docker invocation to the next command. Elapsed includes
indexing, publication and teardown. Peak RAM comes from cgroup v2
`memory.peak`. GPU utilization uses the same sampling method as above.

| n1-highmem vCPUs | Processes | Threads per stream | Setup | Caller | Elapsed | Peak RAM | Mean GPU | VM + disk |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 4 | 8 | 10m 51s | 32m 25s | 44m 57s | 306.06 GiB | 44.5% | $5.48 |
| 96 | 2 | 8 | 15m 18s | 28m 02s | 45m 01s | 300.93 GiB | 52.2% | $5.49 |
| 64 | 2 | 8 | 10m 50s | 33m 40s | 46m 15s | 273.84 GiB | 42.1% | $4.18 |
| 96 | 4 | 4 | 9m 53s | 46m 32s | 58m 05s | 312.93 GiB | 31.9% | $7.08 |

Two processes on 96 vCPUs cut caller time by 4 min 24 s (13.6%).
Setup took 4 min 27 s longer, leaving elapsed times within four
seconds. The 5.13 GiB difference in peak RAM is smaller than the
variation between this control and the previous four-process peak of
318.93 GiB. Halving CPU threads increased runtime without lowering peak
RAM in this trial. The 64-vCPU worker cost about 24% less than the control,
used 32.22 GiB less peak RAM and took 1 min 17 s longer overall.

All four VCFs matched all 8,141,392 records after headers in the previous
run. We also compared the ordered chromosome, position, reference and
alternate allele fields for all 5,395,859 PASS calls. All matched. The
workers reported zero cgroup OOM events and kills. These checks measure
reproducibility against the prior callset.

Estimated compute and disk charges totaled $30.00, including $7.77
for fresh alignment. GCE rejected 11 A100 and 24 L4 requests because
of capacity. Neither GPU family has a timing here. See the
[worker settings and memory limits](../colo829-recipe.md#inspect-caller-memory).
