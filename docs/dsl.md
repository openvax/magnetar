# Workflow DSL, Runtime Profiles & `runplz >= 5.30.0`

`magnetar` provides a clean Python DSL (`@task`, `@workflow`, `sh()`, `temp()`, `.map()`) that keeps **scientific workflow logic completely separate from cluster/GPU configuration** and compiles strictly to **[`runplz`](https://github.com/pirl-unc/runplz) (`>=5.30.0`)**.

## Writing a Reusable Workflow

```python
from magnetar import RuntimeProfile, sh, task, temp, workflow

@task(tool="parabricks", out="{sample}.markdup.cram", cpu=16, ram_gb=32, vram_gb=16, local_nvme_gb=400)
def align_dna(sample, r1, r2, ref):
    return sh("""
        pbrun fq2bam --ref {ref} --in-fq {r1} {r2} --out-bam {out} --tmp-dir {scratch}
    """)

@task(tool="mutect2", out=temp("{sample}.mutect2.{chrom}.vcf.gz"), cpu=4, ram_gb=16, retries=2)
def call_mutect2(sample, tumor_cram, normal_cram, ref, chrom):
    return sh("""
        gatk Mutect2 -R {ref} -I {tumor_cram} -I {normal_cram} -L {chrom} -O {out}
    """)

@task(tool="samtools", out="{sample}.somatic.vcf.gz", cpu=2, ram_gb=4)
def merge_vcfs(sample, vcfs):
    return sh("bcftools concat -a -O z -o {out} {vcfs}")

@workflow
def somatic_dna(patient, chroms=("chr1", "chr17")):
    normal = align_dna(sample="normal", r1=patient.normal.r1, r2=patient.normal.r2, ref=patient.ref)
    for tumor in patient.tumors:
        t_aln = align_dna(sample=tumor.id, r1=tumor.r1, r2=tumor.r2, ref=patient.ref)
        shards = call_mutect2.map(
            chrom=chroms,
            sample=tumor.id,
            tumor_cram=t_aln.out,
            normal_cram=normal.out,
            ref=patient.ref,
        )
        merge_vcfs(sample=tumor.id, vcfs=shards.out)
```

- **Bash-safe `sh(...)`**: `{var}` placeholders are shell-quoted automatically while Bash `${VAR}` and `awk '{print $1}'` stay untouched.
- **Automatic DAG inference**: passing `t_aln.out` or `shards.out` into a downstream task wires `depends_on` and scatter-gather lists automatically.
- **Local cleanup** removes `temp(...)` files after all declared consumers succeed. It does not delete remote copies. See the [proposed retention policy](execution-and-storage.md#reclaim-space-safely).
- **Cohort fan-out**: compile the exact same `@workflow` over any variable list of patient YAML files via `somatic_dna.compile_cohort([pt1_yaml, pt2_yaml, ...], runtime="hpc-slurm.yaml")`.

## Decoupled Cluster / Cloud `RuntimeProfile` YAML

Keep backend, partition, mirror, and S3/R2 endpoint details out of your scientific code:

```yaml
# slurm-hpc.yaml
backend: slurm
use_gpu: true
slurm_partition: general
slurm_gpu_partition: l40-gpu
slurm_runtime: apptainer
shared_fs_root: /work/users/igi
mirror: r2
r2_endpoint_url: https://<account-id>.r2.cloudflarestorage.com
```

```bash
magnetar workflow build --manifest colo829.yaml --profile slurm-hpc.yaml --output ./wf_out
```

## Capability-Based GPU Scheduling

GPU stages declare a minimum memory requirement with `vram_gb` (`min_gpu_memory_gb`). A runtime profile can request a specific `gpu_model`. Machine selection depends on the backend. See [scheduling and storage](execution-and-storage.md) for how to plan placement and costs.

## `runplz >= 5.30.0` Features Emitted Automatically

| Feature | How `magnetar` wires it |
|---|---|
| **Retries & OOM escalation** | `retries=Retries(n, memory_multiplier=2.0, timeout_multiplier=1.5)` |
| **Dependency scheduling** | A stage starts when its dependencies finish and a slot opens. Set `max_workers` in the site profile or use `--max-workers` (default 8). |
| **Scatter-gather** | Each shard uses a runplz `.spawn()` slot. Consumers wait for all shards. |
| **Local NVMe scratch** | Heavy staging stages (Parabricks 400 GB, STAR / `hifiasm` 250 GB, `isoseq` 200 GB) request `local_nvme_gb`; generated wrappers point `TMPDIR`, `MAGNETAR_SCRATCH_DIR`, and `{scratch}` at `$RUNPLZ_SCRATCH` |
| **Durable cloud publication** | `r2://`, `s3://`, and `gs://` output URIs emit `runplz.storage.output(..., endpoint_url=...)` |
| **Caching & receipts** | Deterministic SHA-256 stage fingerprints, atomic `os.replace` commits, and peak child RSS + walltime JSON receipts |

## External Cloud Objects & Worker Images

- Compiled workflows resolve external object metadata during submission. In Python, call `bind_external_inputs(worker_workflow(spec))` before rendering a driver that reads remote URIs.
- Keep index sidecars adjacent to their data objects (`.fa.fai`, `.bam.bai`, `.cram.crai`); directory inputs such as a STAR genome index require a worker-visible filesystem.
- Supply a complete `--worker-image` (or `--baked-env` for `magnetar cloud`) containing external callers such as DeepSomatic, LongPhase/HiPhase, and `pbfusion`. Each worker validates required binaries before transferring sequencing inputs and records the published destination in `publication_receipt.json`.

