# COLO829 validation and performance plan

Magnetar 0.3.33 · January 1, 2027

**Decision.** Reproduce r30 with the updated worker image before changing
machine counts. Promote a faster configuration only after accounting for
the evidence differences. The [run history](benchmarks.md) ends at r31.
The time budgets below are proposed targets. No new cloud experiment has
been run for this plan.

## 1. Establish a reproducible control

1. Keep the historical image and its matching controller for rollback.
   Record controller revision, image ID, installed package versions, model
   and reference versions, input object generations, regions, host types,
   GPU counts and cache state. Check current releases before building. Freeze
   the chosen stack throughout a comparison. Verify imports and a small GPU
   prediction before allocating a full run.
2. Build the candidate with the same reference data. Check the original
   source sizes and generations as well as local digests for processed files.
   Exercise both fresh and refreshed images against the same fixture.
   The [image builder](../magnetar/cloud_pipeline/worker_image.py) now validates
   contigs during the annotation pass and rejects malformed
   [GENCODE GTF records](https://www.gencodegenes.org/pages/data_format.html).
   Rebuild when the original provenance is absent or inconsistent.
3. Start with four DNA workers and one RNA worker, all 224 vCPUs. Use
   five 96-vCPU callers with 2×G4 each and a 48-vCPU ranker with 1×G4.
   Pin the family and confirm the **actual** machine sizes. Keep two
   chunks per DNA sample, five fixed chromosome groups and the original
   handoff format. See the [recipe](colo829-recipe.md).
4. Run the new stack with RNA read reuse off first. Compare the upgraded
   stack with the historical control. Investigate any change before using
   the new results as a baseline. Then change just one factor per comparison.
   A warm replay can explain a stage. Only a cold run counts toward the goal.

## 2. Resolve correctness questions before tuning

| Owner and finding | Experiment and acceptance check |
| --- | --- |
| Magnetar [#363](https://github.com/openvax/magnetar/issues/363), callset drift | Keep software and inputs fixed. Compare one versus two DNA workers per sample with the same chromosome groups. Then freeze the alignments and compare five versus six groups. Repeat an unchanged control to measure nondeterminism. Reconcile the 14 r29-only and 16 r30-only small calls and the 10 unique SV records on each side. Retain normalized and raw differences. |
| Alignment and SV recovery | Compare primary read multisets, orientation, qualities, mapping quality, CIGAR, read groups, supplementary records and SA tags. Check unmapped and noncanonical counts separately. Use whole-reference alignment with tied paralogs and chimeras spanning two or three groups. Compare secondary-output policies separately. Check phase blocks, split-read evidence, copy-number bins and breakends against the unsharded control and the same public truth sets. |
| Vaxrank [#1444](https://github.com/openvax/vaxrank/pull/1444), fusion review and Parquet | Replay all 16 translated fusions. Trace source IDs through the 14 historical ranked windows and review entries. Preserve counts, caller, units, DNA reconciliation and missing versus zero. Review RNA-only calls and investigate possible readthroughs, paralogs and immunoglobulin sources without assuming contamination. Round-trip mixed sources, cache keys and allele-independent processing rows. Explain every fully empty column before removing it. |
| Isovar and Vaxrank, same-codon warnings | Reproduce CYP4F2 and SLC4A5 with phased, contradictory and missing evidence. Report which calls were excluded and why. No inferred phase from proximity alone. Include both CDKN2A reading frames and the RNA-supported BRAF control. |
| Flyby, Sleuth and Magnetar [#319](https://github.com/openvax/magnetar/issues/319) | Compare explicit purity, inferred purity and missing evidence. Record which source won. COLO829 supplies 1.0, so bypassing inferred purity is expected. Trace cancer-type inference into the audit, classify unmapped transcript IDs, and distinguish absent genes from measured zero. Investigate the stromal warning without suppressing it. Check HLA RNA evidence, focal PTEN loss, B2M, STAT3, sex-chromosome handling and clonality against controls. |

For every comparison, reconcile all 181 ordered source windows, sequences,
coordinates, scores and review decisions. Require all five DIA-MS peptide,
source and allele matches and three RNA-assembled controls. Compare fusion
junctions and variant calls independently. Document any intentional
correction before updating expected outputs. Keep unresolved differences
visible and exclude affected runs from speed claims.

## 3. Measure and remove delays in order

The [timing records](benchmarks/colo829_timings.json) show 689 s of
active ranking in r30 and 1,394 s in r31. Vaxrank accounted for 529 s
and 1,112 s. The MHC batch **inside** those totals was 20.5 s and
39.9 s and includes host work. Neither figure measures GPU utilization.
The rank host, chromosome grouping and scheduler all changed.

| Work | Change to test | Evidence to collect |
| --- | --- | --- |
| Magnetar [#369](https://github.com/openvax/magnetar/issues/369) | Trace publication, verification, input availability, rank startup, profiler overlap and each blocking join. Compare G4-48 and G4-96 on identical local inputs with one visible GPU, first at fixed worker count. | Wall time, process-tree CPU seconds, effective worker count, RAM, disk and network throughput, GPU activity and idle cost. Show overlapping spans on one timeline. |
| Isovar [#1165](https://github.com/openvax/isovar/issues/1165) | Measure worker startup, fetching, decoding, reconstruction, IPC and the last batch. Sweep worker counts within memory limits. Compare one versus automatic decompression threads. Prioritize heavy locality groups only if the tail is material. | Distribution of batch times and decoded bases, pool throttling, RAM, timeouts and evidence parity. The current SV path caps both G4 hosts at 36 requested workers. |
| Vaxrank [#1442](https://github.com/openvax/vaxrank/issues/1442) and [#1443](https://github.com/openvax/vaxrank/issues/1443) | Benchmark the optimized selector first. Eliminate repeated scoring or preparation, then test bounded source-level work and independent writers. Keep deduplication and tie-breaking global. | Separate selection from output time. Test sparse and dense fragments, tied scores, repeated IDs, missing values, failed writers, replay and full report completeness. |
| Magnetar [#321](https://github.com/openvax/magnetar/issues/321) | Time sidecar merge, phasing subset, Severus and final merge. Stage verified inputs early. Compare a fused read pass only after measuring the dominant cost. | Preserve coverage, split and supplementary reads, normal evidence, intra- and interchromosomal calls. Keep SV, fusion and RNA completion checks. |
| Magnetar [#366](https://github.com/openvax/magnetar/issues/366) | Compare the default path with `--reuse-rna-reads`. Keep one global quantification pass. Start warming one rank VM near the end of the slower input path. | Check read order sensitivity, transcript and gene estimates, fusion evidence, scratch limits, late uploads and both completion orders. Measure net time saved after disk writes. |

The proposed run budget is 16 min DNA, 12 min calling, no exposed
RNA delay, 1 min rank startup and 9 min active ranking. The sum is 38 min.
Measure elapsed time directly. Count each transfer or concurrent task only
once. Skip additional GPUs unless a profile demonstrates a scalable GPU cost.

## 4. Make scheduling predictable and keep the code small

- Replay the r24 prewarm stall, r26 replacement, r27 launch failure,
  r29 shortage and r31 placement fallback. Include small subsets,
  constrained quotas, partial input sizes, slow uploads, lost capacity,
  delayed SSH readiness, cancellation and failed receipts. Distinguish
  skipped checkpoints from failures. Use seeded synthetic workloads and
  historical scenarios to check time and cost estimates, including outliers.
- Compare the heaviest caller with its peers over repeated runs before
  changing chromosome weights. Keep chromosomes intact. Change worker
  count, grouping and regional placement separately. Include transfer
  charges and queue time. Admit only approved regions and feasible
  machine types. Record all failed attempts and never bill a started
  task twice through an automatic retry.
- Check asynchronous teardown after verified delivery against
  [runplz #521](https://github.com/pirl-unc/runplz/issues/521). Inventory
  workers, disks and scratch after success, failure and cancellation.
  Keep retained reports and verification receipts. Require zero leaked
  resources and account for idle time.
- Keep one package list and one annotation and manifest writer for both
  image paths. Replace tests of source text with tests of staged assets
  and the installed CLI. Next, separate rank preparation, execution and
  publication using the existing runplz workflow. Remove duplicate
  branches only after replay demonstrates parity. Preserve the historical
  control and supported input formats. Keep cloud and local behavior in
  one execution model under [#306](https://github.com/openvax/magnetar/issues/306).

## 5. Release and qualification

Ship upstream fixes first. Run focused tests, the full suite, lint, type
checks and all four CI versions. Verify the installed worker versions
and repeat the evidence checks on the candidate image. Publish the
comparison with every completed run back to v7 and list failures separately.
Include actual CPU and GPU counts by stage, versions, reads to report,
submission to verification, estimated dollars, validation and cleanup.

Proposed acceptance requires **three consecutive matched cold runs**,
each below 40 min and at most $32 estimated under the r30 accounting
method. Record median, worst case, failures and substitutions. Three runs
give an initial repeatability check only. The previous static preflight
estimated $27.05 and required $33.51 including contingency. Recompute
before provisioning, honor the approved limit and stop if the plan is
infeasible. The estimate cannot guarantee the invoice.

If a check fails, keep the original worker and controller available,
disable the experimental path, and retain the smallest reproducible
failure case. Do not change the baseline to make a faster run pass.
