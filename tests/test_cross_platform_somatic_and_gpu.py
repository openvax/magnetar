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

"""Tests for cross-platform somatic SNV callers (DeepSomatic, ClairS, chrom-scattered Mutect2) & GPU profiles."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from magnetar import (
    PipelineInputs,
    assemble_vaxrank_inputs,
    build_plan,
    render_runplz_script,
    run_doctor,
    run_pipeline,
)
from magnetar.cli import main as cli_main


def test_presets_gpu_and_conservative_bwa_planning():
    plan_bwa = build_plan(
        PipelineInputs(
            sample="CLIN_BWA",
            tumor_dna_fastq_1="gs://igi/t_R1.fq.gz",
            tumor_dna_fastq_2="gs://igi/t_R2.fq.gz",
            normal_dna_fastq_1="gs://igi/n_R1.fq.gz",
            normal_dna_fastq_2="gs://igi/n_R2.fq.gz",
            rna_fastq_1="gs://igi/rna_R1.fq.gz",
            rna_fastq_2="gs://igi/rna_R2.fq.gz",
        ),
        preset="openvax-bwa",
        backend="slurm",
    )
    assert plan_bwa.tool_names[0] == "bwa-mem2"
    assert plan_bwa.runtime_profile == "cpu"
    assert plan_bwa.gpu_type is None
    script_bwa = render_runplz_script(plan_bwa)
    ast.parse(script_bwa)
    assert "gpu=None" in script_bwa

    plan_gpu = build_plan(
        PipelineInputs(
            sample="CLIN_GPU",
            tumor_dna_fastq_1="gs://igi/t_R1.fq.gz",
            tumor_dna_fastq_2="gs://igi/t_R2.fq.gz",
            normal_dna_fastq_1="gs://igi/n_R1.fq.gz",
            normal_dna_fastq_2="gs://igi/n_R2.fq.gz",
            rna_fastq_1="gs://igi/rna_R1.fq.gz",
            rna_fastq_2="gs://igi/rna_R2.fq.gz",
            gpu_type="A100",
        ),
        preset="openvax-gpu",
        backend="modal",
    )
    assert plan_gpu.tool_names[:2] == ("parabricks", "deepsomatic")
    assert plan_gpu.runtime_profile == "gpu"
    assert plan_gpu.gpu_type == "A100"
    assert any("gpu='A100'" in n for n in plan_gpu.notes)
    script_gpu = render_runplz_script(plan_gpu)
    ast.parse(script_gpu)
    assert "gpu='A100'" in script_gpu
    assert "pbrun" in script_gpu
    assert "deepsomatic" in script_gpu

    with pytest.raises(ValueError, match="Unknown deepsomatic_model"):
        PipelineInputs(sample="BAD", deepsomatic_model="INVALID_MODEL")


def test_deepsomatic_clairs_and_doctor_checks():
    plan_ont = build_plan(
        PipelineInputs(
            sample="ONT_SOM",
            tumor_dna_bam="gs://igi/ont_tumor.bam",
            normal_dna_bam="gs://igi/ont_normal.bam",
            long_reads=True,
            minimap2_preset="map-ont",
            use_gpu=True,
            deepsomatic_model="ONT",
            clairs_platform="ont_r10_dorado_sup_5khz",
        ),
        tools=("deepsomatic", "clairs"),
        backend="gcp",
    )
    assert plan_ont.tool_names == ("deepsomatic", "clairs")
    assert plan_ont.runtime_profile == "gpu"
    assert plan_ont.gpu_type == "L4"
    script = render_runplz_script(plan_ont)
    ast.parse(script)
    assert "run_deepsomatic" in script
    assert "run_clairs" in script

    doc = run_doctor(tools="parabricks,deepsomatic,clairs", backend="modal")
    checked_bins = {c.name for c in doc.checks}
    assert {"pbrun", "run_deepsomatic", "run_clairs"}.issubset(checked_bins)


def test_local_chrom_scattered_mutect2_execution(tmp_path, monkeypatch):
    """Verify parallel chromosome-scattered Mutect2 scatter -> MergeVcfs -> MergeMutectStats -> FilterMutectCalls."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    gatk_log = tmp_path / "gatk_calls.jsonl"

    (bin_dir / "gatk").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(gatk_log)!r}, "a", encoding="utf-8") as lh:
    lh.write(json.dumps(sys.argv[1:]) + "\\n")
sub = sys.argv[1]
if sub == "CreateSequenceDictionary":
    Path(sys.argv[sys.argv.index("-O") + 1]).write_text("@HD\\tVN:1.6\\n", encoding="utf-8")
elif sub == "Mutect2":
    out_p = Path(sys.argv[sys.argv.index("-O") + 1])
    out_p.write_text("##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n", encoding="utf-8")
    Path(str(out_p) + ".stats").write_text("statistic\\tvalue\\n", encoding="utf-8")
    f1r2 = Path(sys.argv[sys.argv.index("--f1r2-tar-gz") + 1])
    f1r2.write_text("f1r2", encoding="utf-8")
elif sub == "MergeVcfs":
    Path(sys.argv[sys.argv.index("-O") + 1]).write_text("##fileformat=VCFv4.2\\n", encoding="utf-8")
elif sub == "MergeMutectStats":
    Path(sys.argv[sys.argv.index("-O") + 1]).write_text("merged_stats", encoding="utf-8")
elif sub == "LearnReadOrientationModel":
    Path(sys.argv[sys.argv.index("-O") + 1]).write_text("ro_model", encoding="utf-8")
elif sub == "FilterMutectCalls":
    out_p = Path(sys.argv[sys.argv.index("-O") + 1])
    out_p.write_text(
        "##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\nchr1\\t100\\t.\\tA\\tT\\t.\\tPASS\\t.\\n",
        encoding="utf-8",
    )
    if str(out_p).endswith(".vcf.gz"):
        Path(str(out_p) + ".tbi").write_bytes(b"TBI")
""",
        encoding="utf-8",
    )
    (bin_dir / "samtools").write_text(
        """#!/usr/bin/env python3
import sys
if sys.argv[1] == "view" and "-H" in sys.argv:
    print("@SQ\\tSN:chr1\\tLN:1000")
    print("@RG\\tID:N\\tSM:SAMPLE_N")
""",
        encoding="utf-8",
    )
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\nACGT\n>chr2\nACGT\n", encoding="utf-8")
    tum_bam = tmp_path / "tumor.bam"
    norm_bam = tmp_path / "normal.bam"
    tum_bam.write_bytes(b"BAM")
    norm_bam.write_bytes(b"BAM")
    out_dir = tmp_path / "m2_scatter_out"

    plan = build_plan(
        PipelineInputs(
            sample="SCAT01",
            species="mouse",
            genome_build="GRCm39",
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            reference_fasta=str(ref_fa),
            mutect2_chromosomes=("chr1", "chr2"),
        ),
        output=str(out_dir),
        tools=("mutect2",),
        backend="local",
    )
    assert any("chromosome-scattered in parallel across 2 intervals" in n for n in plan.notes)

    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.executed is True
    manifest = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["mutect2"]["status"] == "ok"
    assert manifest["stages"]["mutect2"]["mode"] == "scattered_2_contigs"

    calls = [json.loads(line) for line in gatk_log.read_text(encoding="utf-8").splitlines()]
    m2_calls = [c for c in calls if c[0] == "Mutect2"]
    assert len(m2_calls) == 2
    assert {c[c.index("-L") + 1] for c in m2_calls} == {"chr1", "chr2"}
    assert any(c[0] == "MergeVcfs" for c in calls)
    assert any(c[0] == "MergeMutectStats" for c in calls)
    assert any(c[0] == "LearnReadOrientationModel" for c in calls)
    assert any(c[0] == "FilterMutectCalls" and "--stats" in c and "--ob-priors" in c for c in calls)

    assembled = assemble_vaxrank_inputs(out_dir, sample="SCAT01")
    assert any("SCAT01.mutect2.somatic_snv_indel.vcf.gz" in p for p in assembled.vcf_paths)


def test_local_parabricks_deepsomatic_and_clairs_shims(tmp_path, monkeypatch):
    """Verify Parabricks fq2bam -> DeepSomatic (pbrun + run_deepsomatic) and ClairS shims + assembly discovery."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    pb_log = tmp_path / "pbrun_calls.jsonl"
    cs_log = tmp_path / "clairs_calls.jsonl"

    (bin_dir / "pbrun").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(pb_log)!r}, "a", encoding="utf-8") as lh:
    lh.write(json.dumps(sys.argv[1:]) + "\\n")
sub = sys.argv[1]
if sub == "fq2bam":
    out_bam = Path(sys.argv[sys.argv.index("--out-bam") + 1])
    out_bam.write_bytes(b"PB_BAM")
    Path(str(out_bam) + ".bai").write_bytes(b"BAI")
elif sub == "deepsomatic":
    out_vcf = Path(sys.argv[sys.argv.index("--out-variants") + 1])
    out_vcf.write_text("##fileformat=VCFv4.2\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "run_clairs").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(cs_log)!r}, "a", encoding="utf-8") as lh:
    lh.write(json.dumps(sys.argv[1:]) + "\\n")
out_d = Path(sys.argv[sys.argv.index("--output_dir") + 1])
(out_d / "output.vcf.gz").write_text("##fileformat=VCFv4.2\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "bcftools").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (bin_dir / "tabix").write_text(
        "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\nPath(sys.argv[-1] + '.tbi').write_bytes(b'TBI')\n",
        encoding="utf-8",
    )
    (bin_dir / "samtools").write_text(
        "#!/usr/bin/env python3\nimport sys\nif len(sys.argv) >= 2 and sys.argv[1] == 'view' and '-H' in sys.argv:\n    print('@SQ\\tSN:chr1\\tLN:1000')\n",
        encoding="utf-8",
    )
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho 'GPU 0: Fake GPU'\n", encoding="utf-8")
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\nACGT\n", encoding="utf-8")
    t1 = tmp_path / "t_R1.fq.gz"
    t2 = tmp_path / "t_R2.fq.gz"
    n1 = tmp_path / "n_R1.fq.gz"
    n2 = tmp_path / "n_R2.fq.gz"
    for p in (t1, t2, n1, n2):
        p.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")

    out_dir = tmp_path / "gpu_out"
    plan = build_plan(
        PipelineInputs(
            sample="GPU01",
            species="mouse",
            genome_build="GRCm39",
            tumor_dna_fastq_1=str(t1),
            tumor_dna_fastq_2=str(t2),
            normal_dna_fastq_1=str(n1),
            normal_dna_fastq_2=str(n2),
            reference_fasta=str(ref_fa),
            use_gpu=True,
        ),
        output=str(out_dir),
        tools=("parabricks", "deepsomatic", "clairs"),
        backend="local",
    )
    run_pipeline(plan, execute=True, fail_fast=True)
    manifest = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["parabricks"]["status"] == "ok"
    assert manifest["stages"]["deepsomatic"]["status"] == "ok"
    assert manifest["stages"]["deepsomatic"]["model_type"] == "WGS"
    pb_calls = [json.loads(ln) for ln in pb_log.read_text(encoding="utf-8").splitlines()]
    ds_call = next(c for c in pb_calls if c[0] == "deepsomatic")
    assert "--mode" in ds_call and "shortread" in ds_call
    assert "--model-type" not in ds_call
    assert manifest["stages"]["clairs"]["status"] == "ok"
    assert manifest["stages"]["clairs"]["platform"] == "ilmn"

    assembled = assemble_vaxrank_inputs(out_dir, sample="GPU01")
    vcf_names = {Path(p).name for p in assembled.vcf_paths}
    assert "GPU01.deepsomatic.somatic_snv_indel.vcf.gz" in vcf_names
    assert "GPU01.clairs.somatic_snv_indel.vcf.gz" in vcf_names


def test_cli_gpu_and_mutect2_chromosomes_dry_run(tmp_path, capsys):
    out_dir = tmp_path / "cli_gpu_out"
    rc = cli_main([
        "run",
        "--sample", "PT_CLI",
        "--tumor-dna-bam", "gs://igi/t.bam",
        "--normal-dna-bam", "gs://igi/n.bam",
        "--tools", "deepsomatic,mutect2",
        "--gpu",
        "--gpu-type", "A100",
        "--deepsomatic-model", "WES",
        "--mutect2-chromosomes", "chr1,chr2,chr3",
        "--backend", "modal",
        "--output", str(out_dir),
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["runtime_profile"] == "gpu"
    assert payload["plan"]["gpu_type"] == "A100"
    assert payload["plan"]["inputs"]["deepsomatic_model"] == "WES"
    assert payload["plan"]["inputs"]["mutect2_chromosomes"] == ["chr1", "chr2", "chr3"]


def test_doctor_reports_samtools_libdeflate_status(tmp_path, monkeypatch):
    bin_dir = tmp_path / "fake_samtools"
    bin_dir.mkdir()
    sam = bin_dir / "samtools"
    sam.write_text("#!/usr/bin/env bash\necho 'samtools 1.25'\necho 'Features: libdeflate=no'\n", encoding="utf-8")
    sam.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")

    rep_no = run_doctor(tools=("minimap2",), backend="local")
    sam_chk = next(c for c in rep_no.checks if c.name == "samtools")
    assert "without libdeflate" in sam_chk.detail
    assert any("libdeflate" in w for w in rep_no.warnings)

    sam.write_text("#!/usr/bin/env bash\nprintf 'samtools 1.25\\nBuild: \\253\\n'\necho 'Features: libdeflate=yes'\n", encoding="utf-8")
    rep_yes = run_doctor(tools=("minimap2",), backend="local")
    sam_chk_yes = next(c for c in rep_yes.checks if c.name == "samtools")
    assert "libdeflate fast BGZF enabled" in sam_chk_yes.detail
    assert not any("libdeflate" in w for w in rep_yes.warnings)
