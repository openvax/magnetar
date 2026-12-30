# Patient YAML Manifests, Storage Mirrors & Preflight

`magnetar` uses a clean, human-readable **YAML** manifest split between patient-level metadata (`patient:`) and per-sample sequencing assays (`samples:`), while staying backward-compatible with classic OpenVax `input:` YAML and `magnetar.patient_manifest.v1` JSON.

## Schema Example

```yaml
patient:
  id: COLO829
  species: human
  cancer_type: SKCM
  sex: male
  hla:
    - HLA-A*01:01
    - HLA-B*07:02
    - HLA-C*07:02

reference:
  build: GRCh38
  genome: gs://my-bucket/ref/GRCh38_no_alt.fa
  gtf: gs://my-bucket/ref/gencode.v46.gtf

mirrors:
  gcp: gs://my-bucket/colo829
  r2: https://pub-colo829.r2.dev

benchmark:
  somatic_vcf: gs://my-bucket/colo829/truth/COLO829.nygc.somatic.vcf.gz
  sv_vcf: gs://my-bucket/colo829/truth/COLO829.truth.sv.vcf.gz

samples:
  - id: colo829_ilmn_wgs
    role: tumor
    specimen_type: cell_line
    tumor_purity: 1.0
    platform: illumina
    assay: wgs
    cram: gs://my-bucket/colo829/ilmn/COLO829.cram

  - id: colo829bl_ilmn_wgs
    role: normal
    specimen_type: lcl
    platform: illumina
    assay: wgs
    cram: gs://my-bucket/colo829/ilmn/COLO829BL.cram

  - id: colo829_ont_wgs
    role: tumor
    specimen_type: cell_line
    platform: ont
    assay: wgs
    ubam: gs://my-bucket/colo829/ont/COLO829.flowcell{1..3}.ubam

  - id: colo829_bulk_rna
    role: tumor
    specimen_type: cell_line
    platform: illumina
    assay: bulk_rna
    r1: gs://my-bucket/colo829/rna/COLO829_L{001..004}_R1.fq.gz
    r2: gs://my-bucket/colo829/rna/COLO829_L{001..004}_R2.fq.gz
```

## Per-Sample `specimen_type` Values

- `fresh_frozen` / `tissue` (default biopsy)
- `ffpe` (triggers FFPE degradation & deamination context in `magnetar sleuth`)
- `cell_line` (expects near-zero TME/immune/stromal expression, purity ~1.0)
- `lcl` (EBV-immortalized B-lymphoblastoid cell line such as `COLO829BL`; alerts `sleuth` to expect normal IgH/IgK/IgL V(D)J deletions & EBV reads)
- `whole_blood`, `pbmc`, `sorted_til`, `organoid`, `pdx`, `cfdna`

## Wildcards, Brace Ranges & Provenance

- **Brace ranges (`L{001..024}`, `{A,B}`)** expand deterministically offline — including on public HTTPS Cloudflare R2 (`https://*.r2.dev`) where bucket listing isn't available.
- **Local & cloud globs (`*`, `?`, `[...]`)** expand via `gcloud storage ls` / `aws s3 ls` / local `glob`, automatically skipping Illumina `Undetermined_*` reads unless explicitly requested.
- **Strict R1 ↔ R2 lockstep validation** verifies equal counts and 1-to-1 mate pairing before compute starts.
- Use `magnetar preflight --manifest colo829.yaml --resolve-out colo829.resolved.yaml` to freeze expanded concrete URIs into a provenance manifest.

## Multi-Mirror Storage (`gs://` ↔ `r2://` / `https://*.r2.dev`)

Declare `mirrors:` once in your manifest and switch data locality at run time without editing any URIs:

```bash
# On GCP: intra-region GCS traffic (free)
magnetar workflow build --manifest colo829.yaml --profile gcp-gpu.yaml --mirror gcp -o ./wf_gcp

# On Slurm HPC / Modal / Colab: Cloudflare R2 (zero egress fees!)
magnetar workflow build --manifest colo829.yaml --profile slurm-hpc.yaml --mirror r2 -o ./wf_slurm
```

## Preflight Sanity Checks (`magnetar preflight`)

Before submitting cloud or Slurm compute, `magnetar preflight` catches expensive failures in seconds:
1. Missing files, 0-byte transfers, invalid gzip/CRAM magic bytes, and truncated BGZF files missing the 28-byte EOF marker.
2. Pure-Python BAM header `@SQ` parsing (plus `samtools view -H` for CRAM when available) to catch:
   - Unaligned uBAM (`0 @SQ contigs`) accidentally placed in `bam:` instead of `ubam:`
   - Genome build mismatches (`GRCh37` vs `GRCh38` vs `T2T-CHM13`) and `chr1` vs `1` contig prefix mismatches
3. Explicit realignment safety gate: realigning an existing BAM/CRAM (`realign: true`) warns and requires `--allow-realign` so you never silently burn hours re-aligning a 60× WGS BAM by mistake.

## Specimen Selection, Priors, and Assay-Specific Inputs

- **Multi-site / longitudinal selection:** Use `--specimen-id`, `--site`, or `--timepoint` with `magnetar run` or `magnetar finalize` to select one tumor biopsy from a multi-sample manifest (for example, `magnetar run --manifest examples/multisite_multimodal.yaml --timepoint baseline --dry-run -o ./baseline`). DNA and RNA tools are chosen independently per assay, so long-read DNA can accompany Illumina bulk RNA.
- **QC priors vs. measured purity:** Pass `--suspected-purity 0.4` or `--suspected-cancer-type melanoma` for `sleuth` QC comparisons; pass `--tumor-purity` to supply a measured tumor fraction. Human bulk RNA planning enables `trufflepig` deconvolution automatically (`--skip-tools trufflepig` disables it); using RNA purity as a DNA CCF proxy always requires explicit `--allow-rna-purity-proxy` opt-in.
- **Pre-call DNA identity fingerprint:** Supply a small common-SNP panel with `--fingerprint-panel-vcf` to write `alignment_qc.json` and fail early before somatic calling if fewer than five comparable sites are observed or tumor/normal concordance drops below 75%.
- **Paired 10x GEX + V(D)J (TCRsift):** Give paired GEX and V(D)J assays the same `aliquot_id` and mount `simpleaf_index` (with a two-column transcript-to-gene map) and `vdj_reference` on workers; see [`examples/multisite_multimodal.yaml`](../examples/multisite_multimodal.yaml).
- **Single-cell Kinnex arrays:** Raw PacBio Kinnex scRNA requires `--kinnex-adapters`, `--isoseq-primers`, and `--barcode-whitelist`; missing kit resources are reported during planning and single-cell matrices stay separate from bulk expression.
- **Paired GRCh38 HiFi HLA typing:** Both `run` and `workflow build` run T1K and pb-StarPhase on normal DNA (install `magnetar[hla]` for local typing; pb-StarPhase requires Linux x86-64). Review `hla_concordance.json` when callers disagree; tumor allele dropout alone does not establish DNA LOH without matched normal/CN context.

