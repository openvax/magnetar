# Holistic QC (`magnetar sleuth`) & Benchmarking

Rather than dumping raw MultiQC HTML, `magnetar sleuth` produces a concise, high-signal scientific audit (`sleuth_report.json` + `sleuth_report.md`) across a patient's entire sample set:

1. **Sample-swap & tumor-in-normal (TiN) detection**: compares germline genotypes across tumor DNA, normal DNA, RNA, and long/short-read assays.
2. **Cross-platform & replicate somatic concordance**: verifies short-read vs long-read and WES vs WGS somatic agreement (Jaccard index, overlap coefficient, VAF correlation).
3. **Multi-site / multi-timepoint clonal sharing & driver audit**: classifies mutations into truncal vs branch vs private, checks canonical cancer-type drivers & GRCh38 hotspots, and explicitly flags somatic **immune-escape** mutations (`HLA-A/B/C`, `B2M`, `TAP1/2`, `NLRC5`, `CIITA`, `JAK1/2`, `STAT1`, `IFNGR1/2`, `CASP8`, `SERPINB9`, `APLNR`).
4. **Bulk RNA lineage sleuthing, TME deconvolution & host-organ background**:
   - Infers or confirms the annotated cancer type from bulk RNA expression.
   - Integrates [`trufflepig`](https://github.com/pirl-unc/trufflepig) for bulk RNA deconvolution, purity evidence (`purity_evidence.v1`), and cancer-type inference while stripping therapy-recommendation fields so QC stays focused on sample identity and biology.
   - Detects erythrocyte/blood contamination and non-malignant host-organ parenchymal background (e.g., adult hepatocyte RNA in liver metastases, excluding oncofetal `AFP`).
5. **Specimen-type-aware biological context**:
   - `cell_line`: expects near-zero immune/stromal TME (purity ~1.0) instead of flagging biopsy dropout.
   - `lcl` (e.g. `COLO829BL`): flags expected clonal B-cell IgH/IgK/IgL V(D)J deletions and EBV reads in the matched normal so they are not miscalled as somatic SVs.
   - `ffpe`: highlights expected C>T/G>A deamination and short-fragment bias.

See [purity and clonality](clonality.md) for the limits of VCF sharing and the measurements needed to estimate cancer-cell fraction.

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
