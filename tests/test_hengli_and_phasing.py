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

"""Tests for Heng Li hifiasm + lh3/minisv, HiPhase/LongPhase -> Severus --phasing-vcf, and Rust modkit/trgt."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from magnetar import (
    PipelineInputs,
    assemble_vaxrank_inputs,
    build_plan,
    classify_clinical_uris,
    render_runplz_script,
    run_doctor,
    run_pipeline,
)


def test_hengli_hifiasm_minisv_phasing_and_rust_epigenetics_planning_and_rendering(tmp_path):
    # Intake recognizes minisv SV VCFs
    rep = classify_clinical_uris(["gs://igi/PT1/PT1.minisv.somatic_sv.vcf.gz"])
    assert rep.slots_dict()["existing_sv_vcf"] == "gs://igi/PT1/PT1.minisv.somatic_sv.vcf.gz"

    # Full Heng Li + Rust long-read plan: hifiasm -> minisv, bcftools-germline -> longphase -> severus, modkit, trgt
    plan = build_plan(
        PipelineInputs(
            sample="HENG_01",
            tumor_dna_fastq_1="gs://igi/pb_hifi_tumor.fq.gz",
            normal_dna_fastq_1="gs://igi/pb_hifi_normal.fq.gz",
            rna_bam="gs://igi/rna_star.bam",
            annotation_gtf="gs://igi/gencode.gtf",
            long_reads=True,
            minimap2_preset="map-hifi",
        ),
        tools=("minimap2", "hifiasm", "bcftools-germline", "longphase", "severus", "minisv", "modkit", "trgt", "arriba"),
        backend="slurm",
    )
    assert plan.tool_names == (
        "minimap2",
        "hifiasm",
        "bcftools-germline",
        "longphase",
        "minisv",
        "severus",
        "modkit",
        "trgt",
        "arriba",
    )
    assert any("hifiasm diploid normal assembly will feed lh3/minisv" in n for n in plan.notes)
    assert any("Severus (--phasing-vcf)" in n for n in plan.notes)
    assert any("Arriba (-d)" in n for n in plan.notes)

    script = render_runplz_script(plan)
    ast.parse(script)
    assert "hifiasm_repo" in script and "minisv_repo" in script
    assert '"--phasing-vcf"' in script
    assert "longphase" in script and "modkit" in script and "trgt" in script

    # HiPhase with existing_germline_vcf also works without bcftools-germline
    hp_plan = build_plan(
        PipelineInputs(
            sample="PB_HP",
            tumor_dna_bam="/data/pb_tumor.bam",
            normal_dna_bam="/data/pb_normal.bam",
            existing_germline_vcf="/data/normal.germline.vcf.gz",
        ),
        tools=("hiphase", "severus"),
        backend="local",
    )
    assert hp_plan.tool_names == ("hiphase", "severus")
    hp_script = render_runplz_script(hp_plan)
    ast.parse(hp_script)
    assert '"--haplotag-file"' in hp_script and '"--phasing-vcf"' in hp_script

    # Assembly discovers minisv SV VCF into Vaxrank repeatable --vcf
    out_dir = tmp_path / "minisv_out"
    (out_dir / "minisv").mkdir(parents=True)
    (out_dir / "minisv" / "HENG_01.minisv.somatic_sv.vcf.gz").write_bytes(b"vcf")
    assembled = assemble_vaxrank_inputs(out_dir, sample="HENG_01")
    assert assembled.sv_vcf_path and assembled.sv_vcf_path.endswith("HENG_01.minisv.somatic_sv.vcf.gz")
    assert "--vcf" in assembled.recommended_vaxrank_flags

    doc = run_doctor(tools=("hifiasm", "hiphase", "longphase", "minisv", "modkit", "trgt"), backend="local")
    assert {"hifiasm", "hiphase", "longphase", "k8", "minimap2", "modkit", "trgt"} <= {c.name for c in doc.checks}


def test_local_execution_hifiasm_feeds_minisv_and_longphase_feeds_severus(tmp_path, monkeypatch):
    """End-to-end local shim run verifying hifiasm -> minisv -> arriba -d and longphase -> severus --phasing-vcf."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    sev_argv_file = tmp_path / "severus_argv.json"
    arriba_argv_file = tmp_path / "arriba_argv.json"

    (bin_dir / "hifiasm").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
pref = sys.argv[sys.argv.index("-o") + 1]
Path(f"{pref}.bp.hap1.p_ctg.gfa").write_text("H\\tVN:Z:1.0\\nS\\tutg1\\tACGTACGT\\n", encoding="utf-8")
Path(f"{pref}.bp.hap2.p_ctg.gfa").write_text("H\\tVN:Z:1.0\\nS\\tutg2\\tTGCATGCA\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "minimap2").write_text(
        """#!/usr/bin/env python3
print("read1\\t100\\t0\\t100\\t+\\tchr1\\t1000\\t1\\t101\\t100\\t100\\t60")
""",
        encoding="utf-8",
    )
    (bin_dir / "k8").write_text(
        """#!/usr/bin/env python3
import sys
sub = sys.argv[2] if len(sys.argv) > 2 else ""
if sub == "e":
    print("echo 'chr1\\t100\\t200\\tDEL\\tE2E_T'")
elif sub == "extract":
    print("chr1\\t500\\t600\\tDEL\\tE2E_N")
elif sub == "merge":
    for line in sys.stdin:
        print(line, end="")
elif sub == "genvcf":
    print("##fileformat=VCFv4.2")
    print("#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO")
    print("chr1\\t100\\t.\\tA\\t<DEL>\\t.\\tPASS\\tSVTYPE=DEL")
""",
        encoding="utf-8",
    )
    (bin_dir / "minisv.js").write_text("// stub\n", encoding="utf-8")
    (bin_dir / "longphase").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
sub = sys.argv[1]
out_pref = sys.argv[sys.argv.index("-o") + 1]
if sub == "phase":
    Path(f"{out_pref}.vcf").write_text("##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n", encoding="utf-8")
elif sub == "haplotag":
    Path(f"{out_pref}.bam").write_bytes(b"HAPBAM")
""",
        encoding="utf-8",
    )
    (bin_dir / "severus").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
Path({str(sev_argv_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
out_dir = Path(sys.argv[sys.argv.index("--out-dir") + 1])
(out_dir / "somatic_SVs").mkdir(parents=True, exist_ok=True)
(out_dir / "somatic_SVs" / "severus_somatic.vcf").write_text(
    "##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n",
    encoding="utf-8",
)
""",
        encoding="utf-8",
    )
    (bin_dir / "arriba").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
Path({str(arriba_argv_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
out_tsv = Path(sys.argv[sys.argv.index("-o") + 1])
out_tsv.write_text("#gene1\\tgene2\\nEML4\\tALK\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "bcftools").write_text(
        """#!/usr/bin/env python3
import shutil, sys
out_path = sys.argv[sys.argv.index("-o") + 1]
shutil.copy2(sys.argv[-1], out_path)
""",
        encoding="utf-8",
    )
    (bin_dir / "tabix").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
Path(sys.argv[-1] + ".tbi").write_bytes(b"tbi")
""",
        encoding="utf-8",
    )
    (bin_dir / "samtools").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
if len(sys.argv) >= 3 and sys.argv[1] == "index":
    Path(sys.argv[-1] + ".bai").write_bytes(b"bai")
elif len(sys.argv) >= 2 and sys.argv[1] == "view" and "-H" in sys.argv:
    print("@SQ\\tSN:chr1\\tLN:1000")
""",
        encoding="utf-8",
    )
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    (tmp_path / "ref.fa.fai").write_text("chr1\t8\t6\t8\t9\n", encoding="utf-8")
    gtf = tmp_path / "genes.gtf"
    gtf.write_text('chr1\ttest\texon\t1\t8\t.\t+\t.\tgene_id "G1";\n', encoding="utf-8")
    tum_fq = tmp_path / "pb_hifi_tumor.fq"
    norm_fq = tmp_path / "pb_hifi_normal.fq"
    tum_fq.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")
    norm_fq.write_text("@r2\nACGT\n+\nIIII\n", encoding="utf-8")
    tum_bam = tmp_path / "pb_tumor.bam"
    norm_bam = tmp_path / "pb_normal.bam"
    rna_bam = tmp_path / "rna.bam"
    germ_vcf = tmp_path / "normal.germline.vcf"
    for p in (tum_bam, norm_bam, rna_bam):
        p.write_bytes(b"BAM")
    germ_vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n", encoding="utf-8")

    out_dir = tmp_path / "e2e_hengli"
    plan = build_plan(
        PipelineInputs(
            sample="E2E",
            species="mouse",
            genome_build="GRCm39",
            tumor_dna_fastq_1=str(tum_fq),
            normal_dna_fastq_1=str(norm_fq),
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            rna_bam=str(rna_bam),
            existing_germline_vcf=str(germ_vcf),
            reference_fasta=str(ref_fa),
            annotation_gtf=str(gtf),
            long_reads=True,
            minimap2_preset="map-hifi",
        ),
        output=str(out_dir),
        tools=("hifiasm", "longphase", "minisv", "severus", "arriba"),
        backend="local",
    )
    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.returncode == 0
    manifest = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["hifiasm"]["n_contigs"] == 2
    assert manifest["stages"]["minisv"]["used_personal_normal_assembly"] is True

    # Severus received --phasing-vcf from longphase AND haplotagged BAMs!
    sev_argv = json.loads(sev_argv_file.read_text(encoding="utf-8"))
    assert "--phasing-vcf" in sev_argv
    assert sev_argv[sev_argv.index("--phasing-vcf") + 1].endswith("E2E.normal.longphase.phased.vcf.gz")
    assert sev_argv[sev_argv.index("--target-bam") + 1].endswith("E2E_tumor.haplotagged.bam")

    # Arriba received -d <sv_vcf> from minisv/severus!
    arr_argv = json.loads(arriba_argv_file.read_text(encoding="utf-8"))
    assert "-d" in arr_argv
    assert arr_argv[arr_argv.index("-d") + 1].endswith(".somatic_sv.vcf.gz")
