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

"""End-to-end tests for allele-specific HLA status, independent typing controls, and dropout guards (#205, #234, #235)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar.assemble import assemble_vaxrank_inputs, run_vaxrank
from magnetar.hla import build_hla_allele_status_bundle, reconcile_hla, typing_reads


def test_allele_specific_dna_loss_rna_silencing_and_baf_distinction_with_real_vaxrank(tmp_path: Path) -> None:
    """#205: Distinguish allele-specific DNA LOH, RNA silencing, retained, locus-level BAF, and unassessed."""
    # Matched normal T1K + independent pb-StarPhase fully concordant across HLA-A, HLA-B, HLA-C
    dna_dir = tmp_path / "t1k_dna"
    rna_dir = tmp_path / "t1k_rna"
    lilac_dir = tmp_path / "lilac"
    dna_dir.mkdir()
    rna_dir.mkdir()
    lilac_dir.mkdir()

    (dna_dir / "patient_normal_dna_genotype.tsv").write_text(
        "HLA-A\t2\tHLA-A*01:01\t42\t60\tHLA-A*02:01\t40\t60\n"
        "HLA-B\t2\tHLA-B*08:01\t38\t60\tHLA-B*44:02\t39\t60\n"
        "HLA-C\t2\tHLA-C*05:01\t35\t60\tHLA-C*07:06\t36\t60\n",
        encoding="utf-8",
    )
    (tmp_path / "normal.pbstarphase.json").write_text(
        json.dumps(
            {
                "gene_details": {
                    "HLA-A": {"diplotypes": [{"hap1": "01:01:01", "hap2": "02:01:01"}]},
                    "HLA-B": {"diplotypes": [{"hap1": "08:01:01", "hap2": "44:02:01"}]},
                    "HLA-C": {"diplotypes": [{"hap1": "05:01:01", "hap2": "07:06:01"}]},
                }
            }
        ),
        encoding="utf-8",
    )
    # LILAC reports allele-specific DNA loss of HLA-B*08:01 (cn=0.04) and retention of others
    (lilac_dir / "patient.lilac.tsv").write_text(
        "Allele\tRefTotal\tTumorTotal\tTumorCopyNumber\tSomaticMissense\n"
        "A*01:01\t50\t45\t1.05\t0\n"
        "A*02:01\t48\t44\t1.02\t0\n"
        "B*08:01\t46\t2\t0.04\t0\n"
        "B*44:02\t49\t88\t1.92\t0\n"
        "C*05:01\t42\t41\t1.00\t0\n"
        "C*07:06\t43\t40\t0.98\t0\n",
        encoding="utf-8",
    )
    # T1K RNA shows HLA-C*07:06 silenced (0 abundance, qual=0 ignored) while sister HLA-C*05:01 is robustly expressed (120)
    (rna_dir / "patient_rna_genotype.tsv").write_text(
        "HLA-A\t2\tHLA-A*01:01\t95\t60\tHLA-A*02:01\t88\t60\n"
        "HLA-B\t1\tHLA-B*44:02\t110\t60\t.\t0\t-1\n"
        "HLA-C\t1\tHLA-C*05:01\t120\t60\tHLA-C*07:06\t0\t0\n",
        encoding="utf-8",
    )
    (tmp_path / "mhc_baf_audit.json").write_text(
        json.dumps({"chr6p_imbalance": True, "mean_minor_baf": 0.14}),
        encoding="utf-8",
    )

    assembled = assemble_vaxrank_inputs(tmp_path, sample="patient", tumor_purity=0.82)
    assert not assembled.unresolved_hla_loci
    assert assembled.mhc_alleles == (
        "HLA-A*01:01",
        "HLA-A*02:01",
        "HLA-B*08:01",
        "HLA-B*44:02",
        "HLA-C*05:01",
        "HLA-C*07:06",
    )
    assert assembled.mhc_allele_status_path is not None
    status_doc = json.loads(Path(assembled.mhc_allele_status_path).read_text(encoding="utf-8"))
    by_allele = {r["allele"]: r for r in status_doc["alleles"]}
    assert by_allele["HLA-B*08:01"]["status"] == "lost"
    assert by_allele["HLA-B*08:01"]["dna_loh"] is True
    assert by_allele["HLA-B*44:02"]["status"] == "retained"
    assert by_allele["HLA-C*07:06"]["status"] == "silenced"
    assert by_allele["HLA-C*07:06"]["bulk_rna_allele_ratio"] == 0.0
    assert by_allele["HLA-C*05:01"]["status"] == "retained"
    assert by_allele["HLA-A*01:01"]["status"] == "retained"
    assert status_doc["chr6p_locus_imbalance"] is True

    # Real Vaxrank 3.156.0 load_mhc_allele_status() round-trip when vaxrank is installed
    try:
        from vaxrank.mhc_allele_status import load_mhc_allele_status
    except ImportError:
        load_mhc_allele_status = None
    if load_mhc_allele_status is not None:
        bundle = load_mhc_allele_status(assembled.mhc_allele_status_path)
        vx_by_allele = {r.allele: r for r in bundle.alleles}
        assert vx_by_allele["HLA-B*08:01"].status == "lost"
        assert vx_by_allele["HLA-C*07:06"].status == "silenced"
        assert vx_by_allele["HLA-B*44:02"].status == "retained"
        assert vx_by_allele["HLA-A*01:01"].status == "retained"


def test_tumor_t1k_dropout_and_locus_baf_alone_keep_allele_status_unknown(tmp_path: Path) -> None:
    """#235 & #205: Tumor T1K dropout and locus-level BAF alone NEVER drop alleles or fabricate LOH."""
    dna_dir = tmp_path / "t1k_dna"
    dna_dir.mkdir()
    # Verified via manifest receipts even without _normal_dna_genotype suffix and with 'tumor' in sample name!
    norm_tsv = dna_dir / "tumor_patient_germline_genotype.tsv"
    tum_tsv = dna_dir / "tumor_patient_biopsy_genotype.tsv"
    norm_tsv.write_text(
        "HLA-A\t2\tHLA-A*02:01\t40\t60\tHLA-A*03:01\t40\t60\n"
        "HLA-B\t2\tHLA-B*07:02\t35\t60\tHLA-B*07:02\t35\t60\n"
        "HLA-C\t2\tHLA-C*04:01\t30\t60\tHLA-C*07:02\t30\t60\n",
        encoding="utf-8",
    )
    # Tumor T1K omits HLA-A*03:01 and spuriously reports HLA-A*24:02 (reverse dropout)
    tum_tsv.write_text(
        "HLA-A\t2\tHLA-A*02:01\t80\t60\tHLA-A*24:02\t20\t60\n",
        encoding="utf-8",
    )
    pb_json = tmp_path / "normal.pbstarphase.json"
    pb_json.write_text(
        json.dumps(
            {
                "gene_details": {
                    "HLA-A": {"diplotypes": [{"hap1": "02:01", "hap2": "03:01"}]},
                    "HLA-B": {"diplotypes": [{"hap1": "07:02", "hap2": "07:02"}]},
                    "HLA-C": {"diplotypes": [{"hap1": "04:01", "hap2": "07:02"}]},
                }
            }
        ),
        encoding="utf-8",
    )
    baf_json = tmp_path / "mhc_baf_audit.json"
    baf_json.write_text(json.dumps({"chr6p_imbalance": True, "mean_minor_baf": 0.12}), encoding="utf-8")
    (tmp_path / "magnetar_manifest.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "sample": "tumor_patient",
                "stages": {
                    "hla_normal": {
                        "status": "ok",
                        "role": "normal",
                        "outputs": [
                            "t1k_dna/tumor_patient_germline_genotype.tsv",
                            "normal.pbstarphase.json",
                        ],
                    },
                    "hla_tumor": {
                        "status": "ok",
                        "role": "tumor",
                        "outputs": ["t1k_dna/tumor_patient_biopsy_genotype.tsv"],
                    },
                    "mhc_baf": {"status": "ok", "outputs": ["mhc_baf_audit.json"]},
                },
            }
        ),
        encoding="utf-8",
    )

    assembled = assemble_vaxrank_inputs(tmp_path, sample="tumor_patient")
    assert not assembled.unresolved_hla_loci
    # Inherited HLA-A*03:01 survived tumor dropout; spurious tumor-only HLA-A*24:02 excluded!
    assert "HLA-A*03:01" in assembled.mhc_alleles
    assert "HLA-A*02:01" in assembled.mhc_alleles
    assert "HLA-B*07:02" in assembled.mhc_alleles
    assert "HLA-A*24:02" not in assembled.mhc_alleles

    assert assembled.mhc_allele_status_path is not None
    doc = json.loads(Path(assembled.mhc_allele_status_path).read_text(encoding="utf-8"))
    by_allele = {r["allele"]: r for r in doc["alleles"]}
    # Without allele-specific CN/LOH or RNA evidence, ALL statuses remain 'unknown' despite tumor dropout & BAF imbalance!
    assert all(rec["status"] == "unknown" for rec in doc["alleles"])
    assert "omitted_in_tumor_t1k_dna" in by_allele["HLA-A*03:01"]["notes"]
    assert "chr6p_locus_level_imbalance_observed" in by_allele["HLA-A*03:01"]["notes"]


def test_confidently_wrong_t1k_caught_by_independent_caller_blocks_ranking(tmp_path: Path) -> None:
    """#234: Confidently wrong T1K call on HLA-B is caught by pb-StarPhase while resolved loci stay usable."""
    dna_dir = tmp_path / "t1k_dna"
    dna_dir.mkdir()
    norm = dna_dir / "case_normal_dna_genotype.tsv"
    norm.write_text(
        "HLA-A\t2\tHLA-A*02:01\t40\t60\tHLA-A*03:01\t40\t60\n"
        "HLA-B\t2\tHLA-B*07:02\t40\t60\tHLA-B*35:01\t40\t60\n"
        "HLA-C\t2\tHLA-C*04:01\t40\t60\tHLA-C*07:02\t40\t60\n",
        encoding="utf-8",
    )
    starphase = tmp_path / "normal.pbstarphase.json"
    # pb-StarPhase catches wrong HLA-B*35:01 (true is HLA-B*44:02)
    starphase.write_text(
        json.dumps(
            {
                "gene_details": {
                    "HLA-A": {"diplotypes": [{"hap1": "02:01", "hap2": "03:01"}]},
                    "HLA-B": {"diplotypes": [{"hap1": "07:02", "hap2": "44:02"}]},
                    "HLA-C": {"diplotypes": [{"hap1": "04:01", "hap2": "07:02"}]},
                }
            }
        ),
        encoding="utf-8",
    )

    decisions = reconcile_hla(norm, starphase)
    assert decisions["HLA-A"]["status"] == "confirmed"
    assert decisions["HLA-B"]["status"] == "conflict"
    assert decisions["HLA-C"]["status"] == "confirmed"

    assembled = assemble_vaxrank_inputs(tmp_path, sample="case")
    # Confirmed loci remain usable; conflicted HLA-B alleles are held out (never unioned or picked by tool order)
    assert set(assembled.mhc_alleles) == {"HLA-A*02:01", "HLA-A*03:01", "HLA-C*04:01", "HLA-C*07:02"}
    assert assembled.unresolved_hla_loci == ("HLA-B",)
    with pytest.raises(ValueError, match="HLA-B"):
        run_vaxrank(assembled)

    # Missing-data control via direct API keeps all alleles status='unknown'
    missing = build_hla_allele_status_bundle(["HLA-A*02:01", "HLA-A*03:01"])
    assert [r["status"] for r in missing["alleles"]] == ["unknown", "unknown"]


@pytest.mark.skipif(not shutil.which("samtools"), reason="samtools not installed")
def test_unpaired_hifi_reads_preserved_through_typing_reads(tmp_path: Path) -> None:
    """#205: Unpaired flag-0 HiFi reads survive samtools extraction with 100% read count preservation."""
    sam = tmp_path / "hifi_mhc.sam"
    bam = tmp_path / "hifi_mhc.bam"
    lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr6\tLN:170805979"]
    for idx in range(12):
        lines.append(f"hifi_read_{idx}\t0\tchr6\t{29942500 + idx * 10}\t60\t20M\t*\t0\t0\t{'ACGT' * 5}\t{'I' * 20}")
    sam.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["samtools", "view", "-bS", "-o", str(bam), str(sam)], check=True)
    args, count = typing_reads(bam, tmp_path / "hifi_out", threads=2)
    assert count == 12
    assert args[0] == "-u"
    assert Path(args[1]).is_file()
