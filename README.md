# Magnetar

**Heavyweight multi-modality cancer NGS pipeline** from the [OpenVax](https://github.com/openvax) organization — built around a simple, readable Python workflow DSL running on a **single execution backend: [`runplz`](https://github.com/pirl-unc/runplz)** (UNC Slurm HPC + Apptainer, Modal, GCP, Brev, AWS, Google Colab, SSH, or local).

`magnetar` does the heavy raw-sequencing lifting (**everything upstream of vaccine ranking**) across up to **7 concurrent modalities per patient**:

1. Illumina WES (tumor + normal)
2. Illumina WGS (tumor + normal)
3. Oxford Nanopore (ONT) WGS (tumor + normal)
4. PacBio HiFi WGS (tumor + normal)
5. Illumina bulk RNA (tumor)
6. Illumina 10x single-cell RNA (tumor)
7. PacBio Kinnex / MAS-Iso-Seq single-cell RNA (tumor)

Its canonical outputs (consensus somatic SNV/indel + SV VCFs, matched germline VCF, chimeric RNA BAM, fusions, HLA Class I/II typing + LOH + RNA ASE, gene TPM, and shared DNA+RNA `purity_evidence.json`) feed directly into [`vaxrank`](https://github.com/openvax/vaxrank), [`openvax`](https://github.com/openvax/openvax), or any downstream tumor genomics workflow.

## Simple Python DSL on `runplz`

```python
from magnetar import Pipeline

wf = (
    Pipeline("PT01", output_uri="gs://my-bucket/PT01", backend="slurm", gpu=True)
    .stage("align", tool="parabricks", gpu="L4", ram_gb=32, outputs={"bam": "tumor.bam"}, temp_outputs=("raw.sam",))
    .stage("snv", tool="deepsomatic", after=["align"], gpu="L4", ram_gb=32, outputs={"vcf": "somatic.vcf.gz"})
    .stage("sv", tool="severus", after=["align"], ram_gb=24, outputs={"sv_vcf": "somatic_sv.vcf.gz"})
    .stage("assemble", tool="assemble", after=["snv", "sv"], ram_gb=8)
    .build()
)

print(wf.render_summary())
Path("pt01_workflow.py").write_text(wf.render_runplz())
```

Every compiled `runplz` workflow includes:
- **Per-stage pinned containers** (`ajslee/*`, `google/deepsomatic`, `hkubal/clairs`, NGC Clara Parabricks)
- **Content-hash stage receipts** (re-runs automatically when inputs, flags, or container images change)
- **Atomic output staging** (never leaves half-written corrupt outputs on failure)
- **Automatic `temp_outputs` cleanup** once downstream stages succeed
- **Peak child RSS + walltime telemetry** recorded per stage receipt

## CLI Quick Start

```bash
# 1. Inspect available tools and presets
magnetar tools
magnetar presets
magnetar doctor --preset openvax --backend slurm

# 2. Extract URIs from a clinical delivery PDF (BostonGene / Tempus / etc.) -> multi-modality manifest
magnetar intake delivery.pdf --manifest-out patient.manifest.json

# 3. Compile a 7-modality patient manifest into a multi-container runplz workflow
magnetar workflow build --manifest patient.manifest.json --backend slurm --gpu --hifiasm-minisv -o ./wf_out

# 4. Run a single-modality or rapid prep pipeline directly (Colab / Modal / GCP / Slurm / local)
magnetar run --intake delivery.pdf --backend colab -o gs://my-bucket/PT01 --dry-run

# 5. Reconcile somatic SNVs/indels & SVs across Illumina WES/WGS + PacBio + ONT without pooling raw BAMs
magnetar consensus \
  --somatic ILMN_WES=wes.mutect2.vcf.gz \
  --somatic PB_WGS=pb.deepsomatic.vcf.gz \
  --sv PB_SEVERUS=pb.severus.vcf.gz \
  --sv ILMN_MANTA=wgs.manta.vcf.gz \
  -o ./consensus_out

# 6. Assemble canonical downstream / Vaxrank inputs
magnetar assemble ./run_out --sample PT01 --reconcile-vcfs
```

## Curated Tool Stack

- **DNA alignment & QC:** `parabricks` (`fq2bam`/`minimap2` GPU), `bwa-mem2`, `minibwa`, `minimap2` (`map-hifi`/`map-ont`/`sr`), Rust `chopper` + `cramino`
- **Somatic SNVs/indels:** `deepsomatic` (ILMN + PacBio + ONT), `clairs` (ONT/PacBio/ILMN), `mutect2` (parallel chrom-scattered or GPU `pbrun mutectcaller`), `strelka2`
- **Personal normal assembly, phasing & SVs:** Heng Li `hifiasm` -> `lh3/minisv` (`vg`-free), `hiphase` (Rust), `longphase`, `severus`, `manta`, `delly`, `savana`, `nanomonsv`, `sniffles2`
- **Epigenetics & repeats (Rust):** `modkit` (5mC/5hmC), `trgt`
- **Purity, CN & MHC:** Hartwig `AMBER`+`COBALT`+`PURPLE`, `LILAC`, `mhc-baf`, `T1K` (DNA & RNA), `Sequenza`, `FACETS`, `Trufflepig`
- **Bulk & single-cell RNA:** `STAR` (2-pass chimeric) + `Arriba` (`-d` DNA SV wiring), Rust `piscem`+`piscem-infer`, `simpleaf`, `oarfish`, `pbfusion`, `isoseq`, `kallisto`, `salmon`

## License

Apache License 2.0.
