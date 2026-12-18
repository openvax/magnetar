# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for OpenVax-style YAML manifests, zero-dep YAML I/O, and the friendly @task/@workflow DSL."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
import types

import pytest

from magnetar import (
    PatientManifest,
    PipelineTemplate,
    RuntimeProfile,
    WorkflowSpec,
    dumps_yaml,
    load_patient_manifest,
    load_runtime_profile,
    load_workflow_spec,
    loads_yaml,
    save_patient_manifest,
    save_workflow_spec,
    sh,
    task,
    temp,
    workflow,
)
from magnetar.cli import main as cli_main
from magnetar.workflow import compile_manifest_to_workflow


def _force_stdlib_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force magnetar.yaml_io to exercise its pure-stdlib parser even when PyYAML is installed."""
    real_import = importlib.import_module

    def _blocked_yaml(name: str, package: str | None = None):
        if name == "yaml":
            raise ImportError("simulated missing PyYAML")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _blocked_yaml)


def test_zero_dep_yaml_roundtrip_uris_hla_comments_and_block_scalars(monkeypatch):
    _force_stdlib_yaml(monkeypatch)

    raw_yaml = """
# Comment about OpenVax manifest
input:
  id: PT-01  # inline comment
  mhc_alleles:
    - HLA-A*02:01
    - HLA-B*35:01
  tags: [melanoma, "tag # with hash"]
  flags: {dry_run: false, retries: 3, ratio: 0.75}
  tumor:
    - fragment_id: L001
      r1:
      - gs://igi-bucket/PT01_L001_R1.fq.gz
      - gs://igi-bucket/PT01_L002_R1.fq.gz
      notes: |
        line one with gs://example/file
        line two with HLA-A*01:01
"""
    parsed = loads_yaml(raw_yaml)
    assert parsed["input"]["id"] == "PT-01"
    assert parsed["input"]["mhc_alleles"] == ["HLA-A*02:01", "HLA-B*35:01"]
    assert parsed["input"]["tags"] == ["melanoma", "tag # with hash"]
    assert parsed["input"]["flags"] == {"dry_run": False, "retries": 3, "ratio": 0.75}
    assert parsed["input"]["tumor"][0]["r1"] == [
        "gs://igi-bucket/PT01_L001_R1.fq.gz",
        "gs://igi-bucket/PT01_L002_R1.fq.gz",
    ]
    assert "line one with gs://example/file\nline two with HLA-A*01:01" in parsed["input"]["tumor"][0]["notes"]

    # Round-trip including YAML 1.1 boolean-like strings ("yes"/"no"/"on"/"off")
    payload = {
        "name": "yes",
        "mode": "off",
        "uri": "r2://colo829/sample.bam",
        "allele": "HLA-C*07:02",
        "shell": "echo hello\nawk '{print $1}' foo.txt",
        "items": [{"k": 1, "v": True}, {"k": 2, "v": None}],
    }
    emitted = dumps_yaml(payload)
    assert '"yes"' in emitted
    assert '"off"' in emitted
    assert "shell: |-" in emitted
    assert loads_yaml(emitted) == payload


def test_classic_openvax_v1_idh1_config_yaml_loads_unmodified(tmp_path, monkeypatch):
    """Unmodified classic openvax/neoantigen-vaccine-pipeline idh1_config.yaml loads cleanly."""
    _force_stdlib_yaml(monkeypatch)
    idh1_yaml = tmp_path / "idh1_config.yaml"
    idh1_yaml.write_text(
        """input:
  id: idh1-test-sample
  mhc_alleles:
    - HLA-B*35:01
  normal:
    - fragment_id: L001
      type: single-end
      r: /inputs/idh1_r132h_normal.fastq.gz
  tumor:
    - fragment_id: L001
      type: single-end
      r: /inputs/idh1_r132h_tumor.fastq.gz
  rna:
    - fragment_id: L001
      type: single-end
      r: /inputs/idh1_r132h_tumor.fastq.gz
reference:
  build: GRCh37
  genome: /reference-genome/b37decoy/b37decoy.fasta
  dbsnp: /reference-genome/b37decoy/dbsnp.vcf
  transcripts: /reference-genome/b37decoy/transcripts.gtf
  capture_kit_coverage_file: /reference-genome/b37decoy/S04380110_Covered_grch37_with_M.bed
""",
        encoding="utf-8",
    )

    manifest = load_patient_manifest(idh1_yaml)
    assert manifest.patient_id == "idh1-test-sample"
    assert manifest.genome_build == "GRCh37"
    assert manifest.existing_mhc_alleles == ("HLA-B*35:01",)
    assert manifest.reference_fasta == "/reference-genome/b37decoy/b37decoy.fasta"
    assert manifest.snp_panel_vcf == "/reference-genome/b37decoy/dbsnp.vcf"
    assert manifest.annotation_gtf == "/reference-genome/b37decoy/transcripts.gtf"
    assert len(manifest.assays) == 3

    dna_pairs = manifest.dna_pairs()
    assert len(dna_pairs) == 1
    mod_key, tum, norm = dna_pairs[0]
    assert mod_key == "illumina_wes"
    assert tum.fastq_1 == "/inputs/idh1_r132h_tumor.fastq.gz"
    assert tum.target_bed == "/reference-genome/b37decoy/S04380110_Covered_grch37_with_M.bed"
    assert norm is not None and norm.fastq_1 == "/inputs/idh1_r132h_normal.fastq.gz"
    assert len(manifest.rna_assays()) == 1


def test_openvax_yaml_colo829_multilane_merge_mirrors_and_roundtrip(tmp_path, monkeypatch):
    _force_stdlib_yaml(monkeypatch)
    colo_yaml = tmp_path / "colo829.yaml"
    colo_yaml.write_text(
        """# OpenVax-style multi-modality COLO829 manifest
input:
  id: COLO829
  cancer_type: SKCM
  specimen_type: cell_line
  mhc_alleles:
    - HLA-A*01:01
    - HLA-B*08:01

  normal:
    - fragment_id: ilmn_wgs_n_L001
      platform: illumina
      assay: wgs
      aliquot_id: COLO829BL
      r1: gs://igi-colo829/ilmn/COLO829BL_L001_R1.fq.gz
      r2: gs://igi-colo829/ilmn/COLO829BL_L001_R2.fq.gz
    - fragment_id: ilmn_wgs_n_L002
      platform: illumina
      assay: wgs
      aliquot_id: COLO829BL
      r1: gs://igi-colo829/ilmn/COLO829BL_L002_R1.fq.gz
      r2: gs://igi-colo829/ilmn/COLO829BL_L002_R2.fq.gz
    - fragment_id: ont_wgs_n
      platform: ont
      assay: wgs
      aliquot_id: COLO829BL
      bam: gs://igi-colo829/ont/COLO829BL.ont.bam
    - fragment_id: pb_wgs_n
      platform: pacbio_hifi
      assay: wgs
      aliquot_id: COLO829BL
      r:
        - gs://igi-colo829/pacbio/COLO829BL.cell1.hifi.fq.gz
        - gs://igi-colo829/pacbio/COLO829BL.cell2.hifi.fq.gz

  tumor:
    - fragment_id: ilmn_wgs_t_L001
      platform: illumina
      assay: wgs
      aliquot_id: COLO829
      r1: gs://igi-colo829/ilmn/COLO829_L001_R1.fq.gz
      r2: gs://igi-colo829/ilmn/COLO829_L001_R2.fq.gz
    - fragment_id: ilmn_wgs_t_L002
      platform: illumina
      assay: wgs
      aliquot_id: COLO829
      r1: gs://igi-colo829/ilmn/COLO829_L002_R1.fq.gz
      r2: gs://igi-colo829/ilmn/COLO829_L002_R2.fq.gz
    - fragment_id: ont_wgs_t
      platform: ont
      assay: wgs
      aliquot_id: COLO829
      bam: gs://igi-colo829/ont/COLO829.ont.bam
    - fragment_id: pb_wgs_t
      platform: pacbio_hifi
      assay: wgs
      aliquot_id: COLO829
      r:
        - gs://igi-colo829/pacbio/COLO829.cell1.hifi.fq.gz
        - gs://igi-colo829/pacbio/COLO829.cell2.hifi.fq.gz

  rna:
    - fragment_id: bulk_rna_t
      platform: illumina
      assay: bulk_rna
      r1: gs://igi-colo829/rna/COLO829_RNA_R1.fq.gz
      r2: gs://igi-colo829/rna/COLO829_RNA_R2.fq.gz

reference:
  build: GRCh38
  genome: gs://igi-colo829/ref/GRCh38_no_alt.fa
  transcripts: gs://igi-colo829/ref/gencode.v46.gtf

mirrors:
  r2:
    "gs://igi-colo829/": "r2://colo829-mirror/"

truth:
  somatic_vcf: gs://igi-colo829/truth/COLO829.nygc.somatic.vcf.gz
  sv_vcf: gs://igi-colo829/truth/COLO829.valle_inclan.sv.vcf.gz
  regions_bed: gs://igi-colo829/truth/COLO829.highconf.bed
""",
        encoding="utf-8",
    )

    manifest = load_patient_manifest(colo_yaml)
    assert manifest.patient_id == "COLO829"
    assert manifest.cancer_type == "SKCM"
    assert manifest.specimen_type == "cell_line"
    assert set(manifest.modalities()) == {"illumina_wgs", "ont_wgs", "pacbio_hifi_wgs", "illumina_bulk_rna"}

    # L001 + L002 merged into one multi-lane Illumina tumor & normal assay
    ilmn_tum = manifest.assays_by(platform="illumina", assay_type="wgs", role="tumor")
    assert len(ilmn_tum) == 1
    assert ilmn_tum[0].all_fastq_1 == (
        "gs://igi-colo829/ilmn/COLO829_L001_R1.fq.gz",
        "gs://igi-colo829/ilmn/COLO829_L002_R1.fq.gz",
    )
    assert ilmn_tum[0].is_multi_file is True

    # Mirror rewrite to Cloudflare R2
    r2_manifest = manifest.with_mirror("r2")
    assert r2_manifest.reference_fasta == "r2://colo829-mirror/ref/GRCh38_no_alt.fa"
    assert r2_manifest.truth_somatic_vcf == "r2://colo829-mirror/truth/COLO829.nygc.somatic.vcf.gz"
    r2_ilmn_t = r2_manifest.assays_by(platform="illumina", assay_type="wgs", role="tumor")[0]
    assert r2_ilmn_t.all_fastq_1 == (
        "r2://colo829-mirror/ilmn/COLO829_L001_R1.fq.gz",
        "r2://colo829-mirror/ilmn/COLO829_L002_R1.fq.gz",
    )

    # Save & reload OpenVax YAML cleanly (exports split patient: + samples: layout)
    saved_path = save_patient_manifest(manifest, tmp_path / "exported_colo829.yaml")
    yaml_text = saved_path.read_text(encoding="utf-8")
    assert "patient:" in yaml_text
    assert "samples:" in yaml_text
    assert "reference:" in yaml_text
    assert "mirrors:" in yaml_text
    assert "truth:" in yaml_text
    reloaded = load_patient_manifest(saved_path)
    assert reloaded.patient_id == "COLO829"
    assert reloaded.modalities() == manifest.modalities()
    assert reloaded.truth_sv_vcf == manifest.truth_sv_vcf

    # Compiles cleanly through the built-in workflow compiler with --mirror r2
    wf = compile_manifest_to_workflow(manifest, mirror="r2", output="/work/COLO829")
    assert "benchmark_truth" in wf.stage_map()
    assert "r2://colo829-mirror/" in wf.stage_map()["align_illumina_wgs"].inputs["tumor_r1"]


def test_friendly_dsl_infers_dag_supports_variable_patients_and_yaml_spec(tmp_path, monkeypatch):
    _force_stdlib_yaml(monkeypatch)

    @task(
        tool="parabricks",
        cpu=16,
        ram_gb=32,
        vram_gb=16,
        local_nvme_gb=200,
        outputs={"bam": "{sample}.markdup.bam", "metrics": "{sample}.metrics.txt"},
    )
    def align_dna(r1, r2, ref):
        return sh("""
            pbrun fq2bam --ref {ref} --in-fq {r1} {r2} --out-bam {bam} --out-duplicate-metrics {metrics}
        """)

    @task(tool="mutect2", cpu=4, ram_gb=16, retries=2, out=temp("{sample}.mutect2.{chrom}.vcf.gz"))
    def call_mutect2(tumor, normal, ref, chrom):
        return sh("""
            gatk Mutect2 -R {ref} -I {tumor} -I {normal} -L {chrom} -O {out}
        """)

    @task(tool="bcftools-germline", cpu=4, ram_gb=8, out="{sample}.somatic.vcf.gz")
    def merge_vcfs(vcfs):
        return sh("""
            bcftools concat -Oz -o {out} {vcfs}
            tabix -p vcf {out}
        """)

    @workflow
    def somatic_dna(patient, chroms=("chr1", "chr17")):
        for pair in patient.dna_pairs(platform="illumina"):
            t_out = align_dna(pair.tumor.r1, pair.tumor.r2, patient.ref, sample=pair.tumor.id)
            n_out = align_dna(pair.normal.r1, pair.normal.r2, patient.ref, sample=pair.normal.id)
            shards = call_mutect2.map(
                chrom=chroms,
                tumor=t_out.bam,
                normal=n_out.bam,
                ref=patient.ref,
                sample=pair.tumor.id,
            )
            merge_vcfs(shards, sample=pair.tumor.id)

    # Calling a @task outside a @workflow raises a clear error
    with pytest.raises(RuntimeError, match="inside a @workflow"):
        align_dna("a.fq.gz", "b.fq.gz", "ref.fa", sample="S1")

    # Patient 1: single site
    pt1_yaml = tmp_path / "pt1.yaml"
    pt1_yaml.write_text(
        """input:
  id: PT_SINGLE
  normal:
    - fragment_id: pt1_norm
      assay: wgs
      r1: gs://b/pt1_n_R1.fq.gz
      r2: gs://b/pt1_n_R2.fq.gz
  tumor:
    - fragment_id: pt1_tum
      assay: wgs
      r1: gs://b/pt1_t_R1.fq.gz
      r2: gs://b/pt1_t_R2.fq.gz
reference:
  build: GRCh38
  genome: gs://b/GRCh38.fa
""",
        encoding="utf-8",
    )

    # Patient 2: two biopsy sites (liver baseline + lung progression)
    pt2_yaml = tmp_path / "pt2.yaml"
    pt2_yaml.write_text(
        """input:
  id: PT_MULTISITE
  normal:
    - fragment_id: blood_n
      assay: wgs
      r1: gs://b/n_R1.fq.gz
      r2: gs://b/n_R2.fq.gz
  tumor:
    - fragment_id: liver_t0
      assay: wgs
      site: liver
      timepoint: baseline
      r1: gs://b/liver_R1.fq.gz
      r2: gs://b/liver_R2.fq.gz
    - fragment_id: lung_t1
      assay: wgs
      site: lung
      timepoint: progression
      r1: gs://b/lung_R1.fq.gz
      r2: gs://b/lung_R2.fq.gz
reference:
  build: GRCh38
  genome: gs://b/GRCh38.fa
""",
        encoding="utf-8",
    )

    # Reusable cluster runtime profile kept completely separate from scientific workflow code
    slurm_profile_path = tmp_path / "unc-slurm.yaml"
    slurm_profile_path.write_text(
        """backend: slurm
use_gpu: true
slurm_partition: general
slurm_gpu_partition: l40-gpu
shared_fs_root: /work/users/igi
""",
        encoding="utf-8",
    )
    loaded_profile = load_runtime_profile(slurm_profile_path)
    assert isinstance(loaded_profile, RuntimeProfile)
    assert loaded_profile.gpu_model is None

    # Same @workflow compiles cleanly across cohort of variable patients without pinning a GPU SKU
    wf_gpu = somatic_dna.compile(pt1_yaml, runtime=slurm_profile_path)
    wf_cpu = somatic_dna.compile(pt1_yaml, backend="slurm", gpu=False)
    cohort = somatic_dna.compile_cohort([pt1_yaml, pt2_yaml], output_root="/work/cohort", runtime=slurm_profile_path)

    assert len(cohort) == 2
    assert len(wf_gpu.stages) == 4  # 2 aligns + 1 scattered mutect2 + 1 merge
    assert len(cohort[1].stages) == 8  # 2 sites x (2 aligns + mutect2 + merge)

    by_id = wf_gpu.stage_map()
    # Capability-based VRAM scheduling (no hardcoded GPU SKU!)
    assert by_id["align_dna_pt1_tum"].resources.min_gpu_memory_gb == 16
    assert by_id["align_dna_pt1_tum"].resources.gpu is None
    assert by_id["align_dna_pt1_tum"].resources.uses_gpu is True
    assert wf_cpu.stage_map()["align_dna_pt1_tum"].resources.uses_gpu is False
    assert set(by_id["call_mutect2_pt1_tum"].depends_on) == {"align_dna_pt1_tum", "align_dna_pt1_norm"}
    assert by_id["call_mutect2_pt1_tum"].is_scattered is True
    assert by_id["call_mutect2_pt1_tum"].scatter_by == "chrom"
    assert by_id["call_mutect2_pt1_tum"].temp_outputs == ("pt1_tum.mutect2.{chrom}.vcf.gz",)
    assert by_id["merge_vcfs_pt1_tum"].depends_on == ("call_mutect2_pt1_tum",)
    assert by_id["merge_vcfs_pt1_tum"].file_lists["vcfs"] == (
        "pt1_tum.mutect2.chr1.vcf.gz",
        "pt1_tum.mutect2.chr17.vcf.gz",
    )

    # Rendered runplz 5.0 script uses min_gpu_memory, local_nvme_gb, Slurm GPU partition, Retries(...), and bounded dispatch
    rendered_gpu = wf_gpu.render_runplz()
    ast.parse(rendered_gpu)
    assert "min_gpu_memory=16" in rendered_gpu
    assert "local_nvme_gb=200" in rendered_gpu
    assert 'backend_config={"slurm": {"partition": \'l40-gpu\'}}' in rendered_gpu
    assert "retries=Retries(2, memory_multiplier=2.0, timeout_multiplier=1.5)" in rendered_gpu
    assert "retry_memory_multiplier=" not in rendered_gpu
    assert ".spawn(*args)" in rendered_gpu and "observe_run(dispatch_ready, STAGE_BY_ID" in rendered_gpu
    assert "vram>=16G" in wf_gpu.render_summary()

    # Save & reload WorkflowSpec as YAML (with literal shell: |- blocks) with zero PyYAML
    wf_yaml = save_workflow_spec(wf_gpu, tmp_path / "somatic_wf.yaml")
    reloaded_wf = load_workflow_spec(wf_yaml)
    assert isinstance(reloaded_wf, WorkflowSpec)
    assert reloaded_wf.stage_map()["merge_vcfs_pt1_tum"].shell == by_id["merge_vcfs_pt1_tum"].shell
    assert reloaded_wf.stage_map()["merge_vcfs_pt1_tum"].file_lists == by_id["merge_vcfs_pt1_tum"].file_lists
    assert reloaded_wf.stage_map()["align_dna_pt1_tum"].resources.min_gpu_memory_gb == 16

    # PipelineTemplate stays purely scientific and binds runtime profile at compile time (and via CLI --profile)
    sci_pipe = PipelineTemplate(include_hifiasm_minisv=True)
    wf_from_profile = sci_pipe.compile(pt1_yaml, runtime=slurm_profile_path)
    assert wf_from_profile.stage_map()["align_illumina_wgs"].resources.min_gpu_memory_gb == 16
    assert wf_from_profile.stage_map()["align_illumina_wgs"].resources.gpu is None

    cli_out = tmp_path / "cli_profile_out"
    rc = cli_main([
        "workflow", "build",
        "--manifest", str(pt1_yaml),
        "--profile", str(slurm_profile_path),
        "--output", str(cli_out),
    ])
    assert rc == 0
    cli_script = (cli_out / "magnetar-pt_single.py").read_text(encoding="utf-8")
    assert "min_gpu_memory=16" in cli_script
    assert 'backend_config={"slurm": {"partition": \'l40-gpu\'}}' in cli_script


def test_friendly_dsl_executes_real_shell_dag_with_bash_vars_scatter_gather_and_temp_cleanup(tmp_path):
    """Execute a compiled @workflow locally via importlib (proving sh(), Bash ${VAR}, awk, scatter-gather, caching, temp cleanup)."""

    @task(
        tool="samtools",
        cpu=2,
        ram_gb=4,
        outputs={"raw_tmp": temp("{sample}.raw.txt"), "kept": "{sample}.kept.txt"},
    )
    def prep_reads(raw_in):
        return sh("""
            TAG=${MAGNETAR_TEST_TAG:-default_tag}
            printf "%s:%s\\n" "$TAG" "$(cat {raw_in})" > {raw_tmp}
            cp {raw_tmp} {kept}
        """)

    @task(tool="mutect2", cpu=2, ram_gb=4, retries=1, out=temp("{sample}.{chrom}.vcf"))
    def call_shard(prep_file, chrom):
        return sh("""
            awk -F: '{print $1}' {prep_file} | sed "s/$/:{chrom}/" > {out}
        """)

    @task(tool="bcftools-germline", cpu=2, ram_gb=4, out="{sample}.merged.vcf")
    def gather_vcfs(vcfs):
        return sh("""
            cat {vcfs} > {out}
        """)

    @workflow
    def mini_pipe(patient, chroms=("chr1", "chr17")):
        pair = patient.dna_pairs()[0]
        prepped = prep_reads(pair.tumor.r1, sample=patient.id)
        shards = call_shard.map(chrom=chroms, prep_file=prepped.raw_tmp, sample=patient.id)
        gather_vcfs(shards, sample=patient.id)

    seed_input = tmp_path / "seed_reads.txt"
    seed_input.write_text("BRAF_V600E", encoding="utf-8")
    manifest = PatientManifest.from_dict(
        {
            "input": {
                "id": "COLO_MINI",
                "tumor": [{"fragment_id": "t1", "assay": "wgs", "r": str(seed_input)}],
            },
            "reference": {"build": "GRCh38"},
        }
    )

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    wf = mini_pipe.compile(manifest, output=str(out_dir), backend="local")
    script = wf.render_runplz()
    ast.parse(script)
    assert "observe_run(dispatch_ready, STAGE_BY_ID, functions, cleanup_temp_outputs" in script

    # Import generated workflow cleanly with a lightweight local runplz shim
    fake_runplz = types.ModuleType("runplz")

    class _LocalFnWrapper:
        def __init__(self, fn):
            self._fn = fn

        def remote(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

        def spawn(self, *args, **kwargs):
            from concurrent.futures import Future
            future = Future()
            future.set_result(self._fn(*args, **kwargs))
            return future

        def map(self, items, **kwargs):
            return [self._fn(item) for item in items]

    class _FakeApp:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **kwargs):
            return lambda fn: _LocalFnWrapper(fn)

        def local_entrypoint(self):
            return lambda fn: fn

    class _FakeImage:
        @staticmethod
        def from_registry(ref):
            return ref

    fake_runplz.App = _FakeApp  # type: ignore[attr-defined]
    fake_runplz.Image = _FakeImage  # type: ignore[attr-defined]
    fake_runplz.Retries = lambda *args, **kwargs: (args, kwargs)  # type: ignore[attr-defined]
    fake_runplz.gather = lambda futs: list(futs)  # type: ignore[attr-defined]

    script_file = tmp_path / "mini_pipe_runplz.py"
    script_file.write_text(script, encoding="utf-8")
    mod_spec = importlib.util.spec_from_file_location("_magnetar_friendly_dsl_exec", script_file)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)

    old_mod = sys.modules.get("runplz")
    sys.modules["runplz"] = fake_runplz
    try:
        mod_spec.loader.exec_module(mod)
    finally:
        if old_mod is None:
            sys.modules.pop("runplz", None)
        else:
            sys.modules["runplz"] = old_mod

    import os

    old_out = os.environ.get("RUNPLZ_OUT")
    os.environ["RUNPLZ_OUT"] = str(out_dir)
    try:
        # Execute entire DAG entrypoint (Wave 1 -> Wave 2 + cleanup Wave 1 temp -> Wave 3 + cleanup Wave 2 temp)
        mod.main()

        # Final merged output gathered both shards cleanly with Bash ${VAR} + awk intact!
        merged = out_dir / "COLO_MINI.merged.vcf"
        assert merged.is_file()
        assert merged.read_text(encoding="utf-8").splitlines() == [
            "default_tag:chr1",
            "default_tag:chr17",
        ]
        # Non-temp output preserved; both temp outputs (including scattered shards!) cleaned up!
        assert (out_dir / "COLO_MINI.kept.txt").read_text(encoding="utf-8").strip() == "default_tag:BRAF_V600E"
        assert not (out_dir / "COLO_MINI.raw.txt").exists()
        assert not (out_dir / "COLO_MINI.chr1.vcf").exists()
        assert not (out_dir / "COLO_MINI.chr17.vcf").exists()

        # Missing inputs cannot validate a receipt. Replay parents before resuming the join.
        with pytest.raises(RuntimeError):
            mod.stage_gather_vcfs_colo_mini.remote()
        mod.main()
        assert '"state": "cached"' in (tmp_path / "events.jsonl").read_text()
        assert merged.read_text().splitlines() == ["default_tag:chr1", "default_tag:chr17"]
    finally:
        if old_out is None:
            os.environ.pop("RUNPLZ_OUT", None)
        else:
            os.environ["RUNPLZ_OUT"] = old_out
