# Holistic QC (`magnetar sleuth`) & Benchmarking

`magnetar sleuth` produces a QC report (`sleuth_report.json` + `sleuth_report.md`) across a patient's entire sample set:

1. **Sample-swap & tumor-in-normal (TiN) detection**: compares germline genotypes across tumor DNA, normal DNA, RNA, and long/short-read assays.
2. **Cross-platform & replicate somatic concordance**: verifies short-read vs long-read and WES vs WGS somatic agreement (Jaccard index, overlap coefficient, VAF correlation).
3. **Call sharing** compares site and timepoint VCFs, records detected drivers and flags immune-escape genes.
4. **Bulk RNA lineage sleuthing, TME deconvolution & host-organ background**:
   - Infers or confirms the annotated cancer type from bulk RNA expression.
   - Integrates [`trufflepig`](https://github.com/pirl-unc/trufflepig) for bulk RNA deconvolution, purity evidence (`purity_evidence.v1`), and cancer-type inference while stripping therapy-recommendation fields so QC stays focused on sample identity and biology.
   - Detects erythrocyte/blood contamination and non-malignant host-organ parenchymal background (e.g., adult hepatocyte RNA in liver metastases, excluding oncofetal `AFP`).
5. **Specimen-type-aware biological context**:
   - `cell_line` screens for unexpectedly high immune and stromal marker scores. It cannot measure purity.
   - `lcl` (e.g. `COLO829BL`): flags expected clonal B-cell IgH/IgK/IgL V(D)J deletions and EBV reads in the matched normal so they are not miscalled as somatic SVs.
   - `ffpe`: highlights expected C>T/G>A deamination and short-fragment bias.

See [purity and clonality](clonality.md) for the limits of VCF sharing and the measurements needed to estimate cancer-cell fraction.

## Reading version 2 reports

The `magnetar.sleuth_report.v2` schema adds
`multisite_clonality.sharing_assessed`. A single site, several assays
of a single specimen, or a union with no calls cannot establish
cross-site sharing. In these cases the three sharing counts and
`truncal_fraction` are null. Check the flag before using them. A v1
report showing 100% sharing for one site provides no evidence for
clonal prevalence.

For multiple sites the legacy `truncal_count`, `branch_count` and
`private_count` fields count calls seen in all, several and one of the
supplied VCFs, respectively. Driver labels have the same limited meaning.
The positive overlap finding is now `SITE_CALL_OVERLAP`, replacing
`TRUNCAL_CLONE_CONFIRMED`. Missing calls can reflect limited detection.

The expression report records the marker scoring method, maximum number
of markers and applicable cell-line warning threshold. The current score
averages log2(TPM + 1) for the highest six markers in each panel, or the
whole panel when smaller. Missing markers contribute zero until the
denominator is reached. Scores of 2.5 or above on either the immune or
stromal panel trigger a warning. Check the score definition and marker
set before comparing historical reports. The [COLO829 rerun](archive/colo829-rerun.md)
illustrates the effect of changing aggregation.

## Gene Lists via `pirlygenes`

When [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) is installed, `magnetar sleuth` dynamically loads all curated gene panels from `pirlygenes` (recording exact per-panel provenance in `gene_list_metadata.panel_sources`):
- Cancer lineage panels (`lineage_genes_by_cancer_type`)
- TME immune & stromal markers (`tme_marker_gene_names`)
- Hemoglobin / blood markers (`hemoglobin_gene_symbols`)
- Normal host-organ parenchymal background panels (`host_organ_background_panels`, added in `pirlygenes 6.5.0`)
- MHC-I/II APM & immune-escape panels (`gene_set_symbols`, `immune_escape_gene_symbols`, added in `pirlygenes 6.5.0`)
- Per-cancer expected driver panels (`cancer-type-genes` / `cancer_driver_gene_symbols`)

When `pirlygenes` is not installed, `magnetar` falls back cleanly to built-in stdlib panels so `magnetar` remains zero-dependency.

## Truth-Set Benchmarking (`magnetar benchmark`)

For reference cell lines such as **COLO829 / COLO829BL** (NYGC / Valle-Inclan truth set), declare `benchmark:` in your YAML manifest or run directly:

```bash
magnetar benchmark consensus/COLO829.consensus.somatic_snv_indel.vcf.gz truth/COLO829.somatic.vcf.gz \
  --regions truth/high_conf.bed \
  --label COLO829 \
  --json
```

Outputs `tp`, `fp`, `fn`, `precision`, `recall`, and `f1` in `magnetar.truth_benchmark.v1` JSON.
