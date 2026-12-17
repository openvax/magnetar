# CRAM-Native Chain & Methylation-Preserving uBAM Streaming

## CRAM-Native WGS Chain

For 60× human WGS (Illumina, ONT, PacBio HiFi), CRAM cuts storage and cloud transfer size by ~40–60% vs BAM. `magnetar` treats `.cram` as a first-class input and output across the WGS stack:

| Stage / Tool | CRAM Native? | Reference Flag Passed Automatically |
|---|---|---|
| `bwa-mem2`, `minibwa`, `minimap2`, `parabricks` | Yes | `-T {ref}` / `--ref {ref}` |
| `samtools`, `bcftools`, `cramino`, `modkit` | Yes | `-T {ref}` |
| `DeepSomatic`, `ClairS`, `GATK Mutect2`, `Strelka2` | Yes | `--ref` / `-R` |
| `Severus`, `Manta`, `DELLY` | Yes | `--referenceFasta` (`Manta`), `-g` (`DELLY`) |
| Hartwig `AMBER` / `COBALT` / `PURPLE` / `LILAC` | Yes | `-ref_genome {ref}` |
| `T1K` (DNA & RNA), `Arriba` | Yes | `-a {ref}` (`Arriba`) |
| `skera`, `isoseq`, `pbfusion`, `longcallR`, `cellsnp-lite` | BAM-only | `magnetar` auto-inserts a lightweight `cram_to_bam` conversion step only when CRAM feeds one of these tools |

### OpenVax Downstream CRAM Status

- [`varcode`](https://github.com/openvax/varcode): Does not open BAM/CRAM alignments.
- [`isovar`](https://github.com/openvax/isovar): Partial CRAM support in `rna_path_context`; full `--cram-reference` / `reference_filename` wiring tracked in [openvax/isovar#844](https://github.com/openvax/isovar/issues/844).
- [`vaxrank`](https://github.com/openvax/vaxrank): Tracks `--cram-reference` forwarding into Isovar in [openvax/vaxrank#1114](https://github.com/openvax/vaxrank/issues/1114).
- [`topiary`](https://github.com/openvax/topiary): Tracks replacing hardcoded `pysam.AlignmentFile(bam_path, "rb")` in `topiary/cli/targets.py` and forwarding `--cram-reference` in [openvax/topiary#735](https://github.com/openvax/topiary/issues/735).

Until those three downstream issues close, `magnetar` keeps the much smaller bulk RNA alignment (`STAR`) as BAM for direct handoff to `isovar` / `vaxrank` / `topiary`, while keeping all heavy WGS alignments CRAM-native.

## Methylation-Preserving uBAM Streaming (`ubam:`)

ONT Dorado and PacBio HiFi unaligned BAMs (`ubam:`) store base-modification tags (`MM`/`ML`, `Mm`/`Ml`) and `@RG` read groups. Running plain `samtools fastq` strips those tags.

`magnetar` streams uBAMs directly into the aligner with zero intermediate FASTQ disk:
- **ONT / PacBio HiFi uBAM**:
  ```bash
  samtools fastq -T MM,ML,Mm,Ml,RG {ubam} | minimap2 -y -ax map-ont -t {cpus} {ref} - | samtools sort --write-index -o {out} -
  ```
  Verified on real `samtools 1.19.2` + `minimap2 2.26` on Google Colab: **50/50** aligned reads retained `MM`, `ML`, and `RG` tags end-to-end, allowing [`modkit`](https://github.com/nanoporetech/modkit) to quantify 5mC/5hmC promoter methylation (e.g., epigenetic HLA/APM silencing) at zero extra storage cost.
- **Illumina uBAM**:
  ```bash
  samtools fastq -T RG {ubam} | bwa-mem2 mem -p -C -t {cpus} {ref} - | samtools sort --write-index -o {out} -
  ```

## Realigning Existing BAM/CRAM (`realign: true`)

When a vendor BAM/CRAM is aligned to a different reference build (e.g. GRCh37 -> GRCh38), set `realign: true` on that sample in YAML and explicitly confirm with `--allow-realign`. `magnetar preflight` detects genome build mismatches (`GRCh37` vs `GRCh38` vs `T2T-CHM13`) and blocks accidental multi-hour realignments unless `--allow-realign` is passed.
