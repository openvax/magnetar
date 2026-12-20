# Live Benchmarks: COLO829 End-to-End Speed & Multi-Modality Accuracy

`magnetar`'s explicit engineering goal is to take a full human tumor/normal WGS + RNA sample (short **or** long read) from cloud object storage (`gs://`, `s3://`, `r2://`) to verified germline + somatic SNVs/indels + somatic SVs + RNA quantification/fusions + holistic QC + **`isovar` / `topiary` / `vaxrank`** vaccine constructs in **under 1 hour on GPU** (and **under 30 minutes** on 4–8× modern GPUs with AVX-512 alignment and pre-baked images) — with **zero BAM / scratch bucket bloat**.

Compare the [paired T4 runs](colo829-rerun.md) with the [two-H100 DeepSomatic run](colo829-h100.md) for measured timing, utilization, cost and output parity.

The earlier GCP benchmark covered `colo829_3node_fast_v7` and the `DONOR_COLO829` cohort. The [cost estimate](#estimated-gcp-cost) covers the time for which the three machines were allocated. The [stage timings](#stage-timings) measure individual tasks, some of which ran concurrently.

---

## 1. Benchmark Dataset & Zero-Cheat Reset Protocol

All inputs were pulled fresh from `gs://igi-cell-line-genomics` (SMaHT UW PacBio Revio SPRQ HiFi WGS + PacBio Kinnex FLNC RNA; `125.1 GiB` total) and **reverted back to unaligned reads** via `samtools reset -O bam,level=0 --no-PG | samtools fastq -T MM,ML,Mm,Ml` so alignment, sorting, phasing, variant calling, SV calling, RNA quantification, and downstream OpenVax ranking ran 100% end-to-end from unaligned sequences while preserving 5mC/6mA methylation tags:

| Assay (Fresh `v7` Alignment QC via Rust `cramino`) | Reads | Yield | Mean Cov | Read N50 | Mapped | Median Identity |
|---|---:|---:|---:|---:|---:|---:|
| **`COLO829BL` Normal PacBio HiFi WGS** | `9.14 M` | `131.23 Gb` | `42.34×` | `16,828 bp` | `99.85%` | `99.79%` |
| **`COLO829` Tumor PacBio HiFi WGS** | `8.12 M` | `127.48 Gb` | `41.13×` | `17,177 bp` | `99.99%` | `99.79%` |
| **`COLO829` Tumor PacBio Kinnex FLNC RNA** | `17.17 M` | `34.95 Gb` | `11.28×` | `2,123 bp` | `100.00%` | `99.88%` |

Cohort cross-modality validation additionally incorporated:
- **ONT R10.4.1 WGS** somatic SNVs (`wf-somatic-snv` / ClairS) and SVs (`wf-somatic-sv`),
- **Broad CCLE Illumina bulk RNA CRAM** (`COLO829_SRR8615617_STAR.cram`, decoded CRAM-natively),
- **`COLO829BLT50` 1:49 dilution** (**2% tumor / 98% normal LCL** PacBio Kinnex FLNC RNA),
- **`COLO829BL` matched-normal EBV-LCL** PacBio Kinnex FLNC RNA control.

---

## 2. Hardware, cost and stage timings (`colo829_3node_fast_v7`)

The three VMs in `us-east1` used eight T4 GPUs in total. They exchanged data over the VPC. CPU-D used local NVMe storage in RAID 0.

- **`CPU-D`**: `c3-standard-176-lssd` (176 Sapphire Rapids vCPUs, 704 GiB RAM) — deleted immediately after Wave 3.
- **`GPU-D`**: `n1-highmem-64` + **4× NVIDIA Tesla T4** (64 vCPU, 416 GiB RAM, Turing SM75) — deleted immediately after `DeepSomatic`.
- **`GPU-C`**: `n1-highmem-96` + **4× NVIDIA Tesla T4** (96 vCPU, 624 GiB RAM) — deleted immediately after Wave 4.

### Estimated GCP cost

At on-demand list prices, we estimate **$97.61 for the v7 window** and
**$123.40 for the full three-VM session**. The session includes $25.79 for
setup and earlier attempts on these machines. Both estimates include retries, idle time and overlapping
cohort work. Neither isolates the incremental cost of a single successful run.

| VM | Create → delete request (EST) | USD/hour | Full session | From v7 launch |
| --- | --- | ---: | ---: | ---: |
| CPU-D | 20:48:13 → 00:07:58 | 10.2324 | $34.07 | $22.88 |
| GPU-D | 20:46:10 → 03:02:01 | 5.4186 | $33.94 | $27.83 |
| GPU-C | 20:44:10 → 04:18:44 | 7.3114 | $55.39 | $46.90 |
| **Total** | | | **$123.40** | **$97.61** |

Local `gcloud` logs place the first v7 worker launch at 21:53:50 EST on
December 17, 2026. Each column uses the time from its own start (VM creation
request or v7 launch) until that VM's deletion request on December 18.
This avoids adding overlapping stage times. Request times approximate billed
uptime. The earlier single-VM speed test is excluded.

Rates use [Compute Engine machine prices](https://cloud.google.com/products/compute/pricing/general-purpose),
[$0.35 per T4-hour](https://cloud.google.com/products/compute/gpus-pricing?hl=en)
and [provisioned disk prices](https://cloud.google.com/compute/disks-image-pricing).
CPU-D had a 200 GiB SSD boot disk and [32 × 375 GiB of local SSD](https://docs.cloud.google.com/compute/docs/general-purpose-machines#c3_machine_types).
Each GPU VM had a 1,000 GiB SSD boot disk. The estimates exclude credits,
discounts, taxes, object storage and network fees. In particular, traffic
between zones `us-east1-d` and `us-east1-c` within the VPC can cost
[$0.01 per GiB](https://cloud.google.com/vpc/network-pricing).
The logs do not establish the billed transfer volume or final invoice.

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
| 05:33:23 → 07:59:47 | 2:38:59 → 5:05:23 | Successful single-process Parabricks start and end in `stage_pbrun_deepsomatic_4gpu_nopart.log` |
| 09:06:38 | 6:12:14 | Primary ranked CSV modification time in the archived summaries |
| 09:13:53 | 6:19:29 | `benchmark/speedtest_audit_summary.json` modification time in the same archive |
| 09:14:33 → 09:15:49 | 6:20:09 → 6:21:25 | GCS object timestamps for Isovar, Topiary (09:15:09) and Vaxrank ranked tables |
| 09:16:21 | 6:21:57 | GCS timestamp of the second HLA condition's PDF |

The audit checks all three tables, reports 209 ranked candidates, and
finds all five assay peptides in both Isovar and Topiary. Archive
modification times and GCS timestamps give a reconstruction to the
second. They do not identify the exact instant the executables exited.
The former 3.8-hour estimate counted one alignment and only the successful
caller and ranker. The CPU worker actually aligned the two genomes in
sequence. See the [under-one-hour plan](colo829-speed-plan.md) for the
next experiment.

### Stage timings

| Wave | Stage | Node | Tool / Key Flags | Measured Wall-Clock | Peak RAM / Notes |
|---|---|---|---|---:|---|
| 0 | Preflight + 5mC check + `gencode.v44.junc.bed` | `CPU-D` | `magnetar preflight` (4 MB GCS range read) | **29.3 s** | Fail-fast header & `MM`/`ML` check |
| 0 | Parallel 125.1 GiB GCS download (3 BAMs) | `CPU-D` | `gcloud storage cp` (100 Gbps NIC) | **70.8 s** | `1.77 GiB/s` aggregate (`rna` 13.7 s, `norm` 64.7 s, `tum` 70.8 s) |
| 1 | Normal HiFi WGS reset + 8-way align + sort | `CPU-D` | `samtools reset -O bam,level=0 \| minimap2 -y -Y --MD --eqx --secondary=no -r 500,500 -z 400,50` | **33.2 min** (`1,994.5 s`) | Mapping `24.8 min` + sort/merge `8.4 min`; `22.6 GB`/shard |
| 1 | Normal WGS QC | `CPU-D` | Rust `cramino` | **76.8 s** | `42.34×`, `99.79%` median identity |
| 1 | Tumor HiFi WGS reset + 8-way align + sort | `CPU-D` | Same streaming zero-uBAM 8×20t pipeline | **32.2 min** (`1,929.5 s`) | Mapping `20.9 min` + sort/merge `11.3 min` |
| 1 | Tumor WGS QC | `CPU-D` | Rust `cramino` | **97.7 s** | `41.13×`, `99.79%` median identity |
| 1 | Kinnex RNA reset + 8-way splice align + FIFO TEE | `CPU-D` | `minimap2 -ax splice:hq -uf --junc-bed -G 500k` -> coord + collated BAM | **24.1 min** (`1,445.0 s`) | Zero-extra-pass TEE for `oarfish` + `pbfusion` + `isovar` |
| 1 | RNA QC + Fusions + Transcript Quant | `CPU-D` | Rust `cramino` + Rust `pbfusion 0.6` + Rust `oarfish 0.14 --genome-alignments` | **5.4 min** (`12.2 s + 60.8 s + 253.7 s`) | `17.17M` FLNC reads quantified cleanly |
| 2 | Early Holistic Sleuth QC (RNA) | `GPU-C` | `magnetar sleuth` + `pirlygenes 6.5.0` | **8.5 s** | **`PASS`** (`SKCM`, `CELL_LINE_PURE_PROFILE`: immune `0.69`, stromal `1.44`, MHC-I/APM `6.55`) |
| 2 | Germline SNV/Indel Calling (42× Normal) | `GPU-C` | Clara Parabricks 4.6 `pbrun deepvariant --mode pacbio` (4× T4) | **33.9 min** (`2,031.9 s`) | `5,394,717` variants in the downstream HiPhase summary (`125 MB` `.vcf.gz`) |
| 2 | **Somatic SNV/Indel Calling (41×/42× T/N)** | **`GPU-D`** | Clara Parabricks 4.6 `pbrun deepsomatic --mode pacbio --num-gpus 4` (single-proc, `-L chr1..chrY`) | **146.4 min** (`8,784 s`) | `42,410` WGS PASS calls; `104–217 GiB` RAM used (`187–300 GiB` free, zero OOM!) |
| 3 | Joint Germline Phasing + T/N Haplotagging | `CPU-D` | Rust `hiphase --threads 160 --io-threads 32` | **22.8 min** (`1,370.3 s`) | **`97.82%` het variants phased** (`2.95M/3.02M`), **block NG50 `657.5 kb`**, max block `18.38 Mb` |
| 3 | Haplotype-Resolved Somatic SV Calling | `CPU-D` | `Severus 1.7 --threads 160 --output-LOH` | **13.0 min** (`777.2 s`) | `164` PASS somatic SVs (`DEL/DUP/INV/INS/BND`) |
| 4 | Coding Exon `±25 bp` & Germline `±10 kb` Prefilter | `GPU-C` | `bcftools` + `magnetar.postprocess` | **12.8 s** (`1.27 s + 11.54 s`) | `42,410 -> 480` coding somatic; `5.39M -> 1,132` phased germline (`1` somatic overlap dropped) |
| 4 | **`vaxrank 3.134` + `isovar 2.8.1` + `topiary 6.18` + `mhcflurry 2.5.44`** | `GPU-C` | Dual-GPU parallel (`all5` on GPU0, `UNC HLA-LOH` on GPU1) | **45.8 min** (`2,750.1 s` `all5`; `2,563.8 s` LOH) | `209` ranked vaccine windows, `20` peptide + `2` mRNA constructs, tumor board dossier, PDF |
| 4 | Final Sleuth + Truth + 2-of-2 Consensus + DIA-MS Audit | `GPU-C` | `magnetar.sleuth` + `compare` + `consensus` | **6.2 s** | Verdict **`PASS`** (`BRAF` detected, `SKCM` confirmed) |
| 4 | Curated Zero-Bloat Bucket Publish | `GPU-C` | `magnetar.publish.ArtifactPublisher` | **~15 s** | **`895.5 MB` curated artifacts** published (0 BAMs/FASTQs; **>99.6% storage reduction** vs ~250 GB scratch) |

---

## 3. Accuracy, Multi-Modality Consensus & DIA-MS Validation

### Somatic SNVs/Indels (PacBio `DeepSomatic` + ONT `ClairS` vs SMaHT DAC Truth)

- **Full WGS `DeepSomatic PASS` (`42,410` calls) vs `SMaHT DAC` (`1,003` VEP consensus calls)**: **`849 / 1,003` (`84.65%`) recall** (the SMaHT VEP file includes UTR, intronic, and non-coding transcripts alongside CDS).
- **Strict `CDS ± 25 bp` (`gencode_v44_coding_exons_pad25.bed`) Cross-Platform Consensus**:

| Callset (`CDS ± 25 bp`) | Called | TP vs SMaHT | Precision | Notes |
|---|---:|---:|---:|---|
| Fresh PacBio SPRQ `pbrun deepsomatic` | `480` | `335` | `0.698` | `209` ranked vaccine windows; **100% top-6 match with SMaHT!** |
| ONT R10.4.1 `wf-somatic-snv` (`ClairS`) | `470` | `339` | `0.721` | `90.2%` PacBio↔ONT concordance (`433` shared!) |
| **`magnetar consensus` 2-of-2 (PacBio ∩ ONT)** | **`433`** | **`328`** | **`0.758` (`+6.0 pts`)** | Eliminates single-platform homopolymer/strand FPs |

### Somatic Structural Variants (`Severus 1.7` + ONT `wf-somatic-sv` -> `magnetar` 2-of-2 Consensus)

| SV Callset | Calls | SMaHT Paulin/Paz v2 (54) TP / P / R / **F1** | Hartwig 2022 (134) TP / **P** / F1 |
|---|---:|---|---|
| Fresh PacBio SPRQ `Severus 1.7 PASS` | `164` | `41` / `0.250` / **`0.759`** / `0.376` | `44` / `0.268` / `0.295` |
| ONT R10.4.1 `wf-somatic-sv PASS` | `100` | `34` / `0.340` / `0.630` / `0.442` | `48` / `0.480` / `0.410` |
| **`magnetar consensus` 2-of-2 (PacBio ∩ ONT)** | **`50`** | **`30` / `0.600` / `0.556` / `0.577` (`+20.1 F1 pts!`)** | **`35` / `0.700` / `0.380`** |

### Multi-Library RNA Complementarity (`isovar 2.8.1` across 4 `DONOR_COLO829` Libraries)

| RNA Library | Mode | Runtime | RNA-Supported Mutant Proteins | Passing All Filters | Notes |
|---|---|---:|---:|---:|---|
| `COLO829` PacBio Kinnex (`17.24M` FLNC) | BAM | `1,020.6 s` | `168` | `95` | `+40` PacBio-only over Illumina |
| `COLO829` Broad CCLE Illumina STAR | **CRAM-native** | `407.8 s` | `141` | `83` | `+13` Illumina-only over PacBio (`128` shared, `181` union) |
| **Pooled `PacBio + Illumina CRAM`** | `--rna-combine-alignment-files` | `2,896.6 s` | **`183` (`+2` over union!)** | **`104` (`+9` vs PB, `+21` vs ILMN)** | Joint read-depth rescue across technologies |
| `COLO829BLT50` (**2% tumor / 98% LCL**) | BAM | `221.9 s` | **`98`** | `49` | **`98/98` (100%) overlap with pure COLO829!** |
| `COLO829BL` Matched Normal EBV-LCL | BAM | `152.7 s` | `14` | `3` | Multiplexed Kinnex barcode carryover on ultra-high-expressed `CDKN2A`/`SF3B1` -> motivated `--normal-bam` (`openvax/isovar#851`) |

### Biognosys DIA-MS Immunopeptidomics Recovery & Stock-Specific HLA LOH

The historical whole-file search included metadata and predicted
proteins. A [column-level recheck](colo829-rerun.md) of the archived
v7 PacBio tables found three of the five benchmark peptides in the
Isovar protein sequences and as exact Topiary peptides. All five
appeared in predicted effects. The other cohort tables require separate
checks before making a recovery claim.

In `vaxrank 3.134.0`'s ranked vaccine windows (`ranked_candidates.csv`):

| Run | Top-6 Candidates (Fresh PacBio `v7` vs 4-Tech `SMaHT`) | `SF3B1` (`AEAATLYGI`) | `NOMO2` (`FIDSEPALV`) | `EPHB4` (`LLESGGREDLTY`) |
|---|---|---:|---:|---:|
| **Fresh `v7` PacBio (`all5` alleles)** | `#1 CDKN2A (348.6)`, `#2 SF3B1 (284.7)`, `#3 NOMO2 (275.9)`, `#4 ARHGAP5`, `#5 CMSS1`, `#6 PJA1` | **Rank #2** | **Rank #3** | Rank #25 |
| **Fresh `v7` PacBio (`UNC HLA-LOH`: `B*08:01`, `C*07:06` lost)** | **`#1 SF3B1 (284.6)`**, **`#2 NOMO2 (237.3)`**, `#3 CDKN2A (193.1)`, `#4 PJA1`, `#5 DCP1B`, `#6 CMSS1` | **Rank #1** | **Rank #2** | Rank #27 |
| **4-Tech `SMaHT` Kinnex (`all5` alleles)** | **100% identical Top-6 & scores** to Fresh `v7` PacBio! | **Rank #2** | **Rank #3** | Rank #26 |
| **4-Tech `SMaHT` Kinnex (`UNC HLA-LOH`)** | **100% identical Top-6 & scores** to Fresh `v7` PacBio! | **Rank #1** | **Rank #2** | Rank #28 |
| **Broad CCLE Illumina STAR CRAM (CRAM-native)** | `#1 CDKN2A`, `#2 ARHGAP5`, **`#3 SF3B1`**, `#4 FZD7`, `#5 NUDT14`, `#6 SMG5` | **Rank #3** | **Rank #10** | Rank #33 |
| **`COLO829BLT50` (2% tumor / 98% normal LCL)** | `#1 CDKN2A`, **`#2 NOMO2`**, **`#3 SF3B1`**, `#4 ARHGAP5`, `#5 ZNF629`, `#6 CMSS1` | **Rank #3** | **Rank #2** | Rank #38 |

> **Key takeaway:** Modeling the UNC stock's `HLA-B*08:01` + `HLA-C*07:06` LOH lifted the two mass-spec-eluted neoantigens straight to **Rank #1 (`SF3B1`)** and **Rank #2 (`NOMO2`)** across the entire melanoma genome — with **bit-for-bit identical Top-6 rankings and scores** between our fresh from-reads PacBio HiFi `v7` run and the 4-technology SMaHT consensus truth set.

---

## 4. Engineering plan

The [under-one-hour plan](colo829-speed-plan.md) budgets each dependency
path, compares A100 and L4 machines in the input region, and defines the
cost and correctness checks before another run. Faster hardware and new
software still need measurements on this workload.

---

## 5. Production Pitfalls Caught Live (Fixed in `magnetar` & Filed Upstream)

1. **Parabricks 4.6 `--run-partition` OOM & CLI traps**: `--run-partition` rejects `.vcf.gz` output, rejects `-L` intervals, and duplicates host RAM across partitions (Partition 3 spiked to `188 GiB` on `chr9` HSAT3 and got OOM-killed while Partitions 0–2 silently ran to minute 87). Single-process `pbrun deepsomatic --mode pacbio --num-gpus 4` peaked at `104–217 GiB` total, streamed `.vcf.gz` natively, accepted `-L chr1..chrY`, and succeeded cleanly. Fixed `magnetar/runner.py` to pass `--mode` (not `--model-type`).
2. **WGS Germline VCF scaling & somatic∩germline overlap crash ([`openvax/varcode#889`](https://github.com/openvax/varcode/issues/889))**: Full 5.39M germline VCF took `365 s` and 41k coding germline took `>20 min` / `21 GiB RAM` in `varcode.GermlineContext`, plus `1` overlapping repeat indel caused a fatal `rc=2` crash. Added [`prefilter_germline_near_somatic`](../magnetar/postprocess.py) (`±10 kb` coding window + overlap dedup -> `10.3 s`).
3. **Severus `REF=N` resolved `SVTYPE=INS`, unplaced contigs, & megabase SV RNA-path stall ([`openvax/varcode#889`](https://github.com/openvax/varcode/issues/889), [`openvax/isovar#851`](https://github.com/openvax/isovar/issues/851))**: `31/164` Severus PASS insertions used `REF=N` + explicit `ALT` sequence, crashing `varcode` in `3.7 s` (`Invalid character(s) in nucleotide string: N`); unplaced `KI270730.1` raised `InvalidContigError`; and megabase SVs (`2.63 Mb` DEL / `19.8 Mb` BND) ballooned `isovar.chimeric_alignment` to `19.3 GiB` RSS / `>50 min`. Added [`sanitize_sv_vcf_for_varcode`](../magnetar/postprocess.py).
4. **PacBio SPRQ Fiber-seq methylation tags**: All `MM:Z:` / `ML:B:C` / `HP:i:` tags survived `samtools reset -O bam,level=0 | samtools fastq -T MM,ML,Mm,Ml | minimap2 -y | hiphase` 100% intact, but ONT `modkit 0.6` failed to parse combined 6mA+5mC PacBio Fiber-seq tags (`MM:Z:A+a.;C+m?;T-a.`). Use `pb-CpG-tools` (`aligned_bam_to_cpg_scores`) for PacBio SPRQ Fiber-seq BAMs and `modkit` for ONT.
5. **Vaxrank / Topiary multi-modality & headless cloud ergonomics ([`openvax/vaxrank#1119`](https://github.com/openvax/vaxrank/issues/1119), [`openvax/topiary#743`](https://github.com/openvax/topiary/issues/743))**: Fixed `magnetar/assemble.py` so `--cancer-type` is never emitted alongside `--gene-expression` (`vaxrank 3.134.0` rejects passing both); documented silent repeated `--bam` overwrite, headless auto-populated PDF Pango crash, `1.7 GB` uncompressed `epitopes.tsv`, and cross-variant GPU `MHCflurry` batching upstream.
