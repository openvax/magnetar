# Purity, clone prevalence and mutant expression

A mutation detected at every visit could still be in a small clone.
A mutation present in every malignant cell might be transcribed by very
few of them. Keep these three questions separate throughout the analysis.

| Question | Measurement | Main inputs |
|---|---|---|
| How much of this sample is malignant? | Specimen or aliquot purity | Matched DNA, allele balance and copy number, or a labeled proxy |
| How many malignant cells carry this mutation? | DNA cancer-cell fraction (CCF) | Allele counts, purity, local copy numbers and mutant multiplicity |
| How many malignant cells transcribe this allele or isoform? | Mutant expression among callable cells, with detection power | Barcoded RNA molecules, malignant cell assignments and locus coverage |

The COLO829 PacBio comparison passes a fixed purity of 1.0 to ranking.
Its Kinnex FLNC library is bulk. Neither a measured purity nor a
single-cell expression fraction can be read from that comparison.

## What works today

The older Magnetar runner contains commands for AMBER, COBALT and
PURPLE. The generic workflow compiler currently creates only one
partial PURPLE invocation for eligible matched human WGS. That template
cannot yet produce a validated result per specimen. See [#37](https://github.com/openvax/magnetar/issues/37).
Use externally verified results when available.

[Hartwig PURPLE](https://github.com/hartwigmedical/hmftools/blob/master/purple/README.md)
uses AMBER allele balance and COBALT depth ratios, with optional somatic
variant inputs. Check the caller's actual fields. [PacBio's HiFi guidance](https://github.com/PacificBiosciences/HiFi-somatic-WDL/blob/main/docs/output.md)
describes missing matched-normal depth in its DeepSomatic configuration
and special long-read segmentation settings. On the [paired COLO829
rerun](archive/colo829-rerun.md) Parabricks 4.6.0-1 returned 42,413 PASS records
with tumor DP and AD but no normal sample column. A paired input alone
does not guarantee paired counts in the output. Recount the matched BAM
where needed, and keep missing data distinct from an observed zero. [Wakhan](https://github.com/KolmogorovLab/Wakhan)
is another candidate for long-read DNA copy number, purity and ploidy.

Magnetar reads a PURPLE purity TSV and can select among scoped evidence.
For a prepared purity record, inspect the choice and its sensitivity
to uncertainty in purity.

```sh
magnetar purity inspect purity-evidence.json
magnetar purity select purity-evidence.json --aliquot-id dna-a \
  --region primary --timepoint t0 --include-ccf-sensitivity --vaf 0.25
```

Selection prefers matched DNA. An RNA-derived proxy from a tool such
as [Trufflepig](https://github.com/pirl-unc/trufflepig) needs explicit
opt-in. Bulk expression deconvolution estimates cell composition.
Inferring a genetic clone also requires mutation information.

[Magnetar sleuth](sleuth.md) compares the presence of calls across VCFs.
Its historical `truncal` label means detected in all supplied callsets.
Use it for screening. Missing coverage, different caller thresholds
or low purity can all explain a missing call.

[Vaxrank's clonality module](https://github.com/openvax/vaxrank/blob/v3.134.0/vaxrank/clonality.py)
can estimate DNA CCF, read external estimates, reconcile callers
and calculate detection-adjusted expression. Its [observation model](https://github.com/openvax/vaxrank/blob/v3.134.0/vaxrank/longitudinal_observations.py)
and [policy](https://github.com/openvax/vaxrank/blob/v3.134.0/vaxrank/longitudinal_policy.py)
already distinguish a measured negative, a missing assessment and
discordant observations. Magnetar's current assembly picks the first
discovered clonality file. It cannot yet export this complete series.

## Reconcile a series

1. **Within a library**, retain read provenance. Recalling or realigning
   the same molecules gives correlated evidence. Count each molecule once.
2. **Within a specimen**, preserve aliquot, enrichment and method.
   Compare independent libraries. Record conflicts between estimates and
   match each target to the correct copy number segment.
3. **Within a visit**, retain each region's purity and power. Recount
   the union of normalized mutations in every suitable sample.
   [PyClone-VI](https://github.com/Roth-Lab/pyclone-vi) can cluster
   mutations across samples. It filters incomplete matrices, making
   callability and exclusion reports essential.
4. **Across visits**, preserve order and distinguish unassessed from
   adequately assessed below threshold. Never join cluster numbers from
   independent fits by their numeric ID. Evaluate [CONIPHER](https://www.nature.com/articles/s41596-023-00913-9)
   if the scientific question requires ancestry and a tree.

Implementation work covers the [observation export](https://github.com/openvax/magnetar/issues/38)
and [joint clustering adapter](https://github.com/openvax/magnetar/issues/40).
[Longitudinal validation](https://github.com/openvax/magnetar/issues/42)
will test the interpretation across sites and visits.

## Long-read single-cell RNA

Start with a DNA-confirmed SNV. Suppose 100 malignant cells pass QC,
20 have informative molecules spanning the locus, and five show the
alternate allele. Report **5 of 20 callable cells**, the 100-cell total,
molecule counts and detection power. The other 80 cells are unassessed.
The data alone cannot distinguish silencing from allelic dropout or
infer the fraction carrying the DNA mutation.

[LongSom](https://github.com/cbg-ethz/LongSom) provides a precedent for
somatic calls and subclonal analysis from long-read single-cell RNA.
[Cardelino](https://www.nature.com/articles/s41592-020-0766-3) links
single-cell transcriptomes to genetic clones. Compare these approaches
to Vaxrank's existing estimator before building a new model.

The [first implementation](https://github.com/openvax/magnetar/issues/39)
should count distinct molecules in one pass per library and preserve
mutant isoform and phase evidence when the same molecule supports them.
The [research question](https://github.com/openvax/magnetar/issues/41)
is how well we can estimate expression of the specific mutant isoform
within each clone. Test assignments on independent genotype evidence,
holding out the target mutation itself. Report uncertainty and abstain
when depth or assignment quality is insufficient.
