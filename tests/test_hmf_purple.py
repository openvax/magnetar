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

"""Comprehensive CI tests for specimen-scoped AMBER, COBALT, PURPLE, and LILAC workflows (#37)."""

from __future__ import annotations

import ast
import gzip
import json
import os
from pathlib import Path

import pytest

from magnetar import (
    HMF_BUNDLE_SCHEMA,
    HMF_MIXTURE_VALIDATION_SCHEMA,
    HMF_OUTPUT_MANIFEST_SCHEMA,
    HMF_RUN_RECEIPT_SCHEMA,
    TOOL_TARGETS,
    AlignmentHeaderSummary,
    AssayInput,
    BackendRuntimeConfig,
    HmfBundleManifest,
    HmfOutputManifest,
    HmfResourceBundle,
    HmfRunReceipt,
    HmfSegmentationConfig,
    HmfToolVersions,
    MixtureReferencePoint,
    PatientManifest,
    PipelineInputs,
    assemble_vaxrank_inputs,
    benchmark_hifi_segmentation,
    build_amber_command,
    build_cobalt_command,
    build_lilac_command,
    build_plan,
    build_purple_command,
    build_scoped_purity_evidence_records,
    compile_manifest_to_workflow,
    load_patient_manifest,
    parse_purple_outputs,
    plan_hmf_compute_budget,
    purple_outputs_to_purity_estimate,
    render_multicontainer_runplz_script,
    render_runplz_script,
    resolve_hmf_specimen_pairs,
    resolve_purple_somatic_vcf_input,
    run_pipeline,
    save_patient_manifest,
    select_purity_for_dna_ccf,
    validate_hmf_mixture_concordance,
    validate_hmf_setup,
    validate_somatic_vcf_depths,
)
from magnetar.handoff import plan_handoff


def _lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


def _create_complete_hmf_resources(root: Path, *, build: str = "GRCh38") -> HmfBundleManifest:
    """Create a complete local HMF reference + resource fixture tree for pre-provisioning tests."""
    ver = "37" if build == "GRCh37" else "38"
    chr1_len = 249250621 if build == "GRCh37" else 248956422
    chr1_name = "1" if build == "GRCh37" else "chr1"

    ref_dir = root / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_fa = ref_dir / f"{build}.fa"
    ref_fa.write_text(f">{chr1_name}\nACGTACGT\n", encoding="utf-8")
    (ref_dir / f"{build}.fa.fai").write_text(f"{chr1_name}\t{chr1_len}\t6\t8\t9\n", encoding="utf-8")
    (ref_dir / f"{build}.dict").write_text(f"@HD\tVN:1.6\n@SQ\tSN:{chr1_name}\tLN:{chr1_len}\n", encoding="utf-8")

    hmf_dir = root / "hmf_res" / ver
    (hmf_dir / "amber").mkdir(parents=True, exist_ok=True)
    (hmf_dir / "cobalt").mkdir(parents=True, exist_ok=True)
    (hmf_dir / "ensembl").mkdir(parents=True, exist_ok=True)
    (hmf_dir / "purple").mkdir(parents=True, exist_ok=True)
    (hmf_dir / "lilac").mkdir(parents=True, exist_ok=True)

    loci = hmf_dir / "amber" / f"GermlineHetPon.{ver}.vcf.gz"
    loci.write_bytes(gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"))
    gc = hmf_dir / "cobalt" / f"GC_profile.1000bp.{ver}.cnp"
    gc.write_text(f"{chr1_name}\t1\t0.45\n", encoding="utf-8")
    (hmf_dir / "ensembl" / "ensembl_gene_data.csv").write_text("GeneId,GeneName\nENSG1,TP53\n", encoding="utf-8")
    driver = hmf_dir / "purple" / f"DriverGenePanel.{ver}.tsv"
    driver.write_text("gene\treportMissense\nTP53\ttrue\n", encoding="utf-8")
    hotspots = hmf_dir / "purple" / f"KnownHotspots.somatic.{ver}.vcf.gz"
    hotspots.write_bytes(gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"))
    (hmf_dir / "lilac" / "hla_ref_nucleotide_sequences.csv").write_text("Allele,Sequence\nA*01:01,ACGT\n", encoding="utf-8")

    res = HmfResourceBundle.discover_from_dir(root / "hmf_res", genome_build=build, reference_fasta=ref_fa)
    return HmfBundleManifest(tools=HmfToolVersions(), resources=res)


def _write_synthetic_purple_outputs(
    manifest: HmfOutputManifest,
    *,
    purity: float,
    ploidy: float = 2.1,
    qc_status: str = "PASS",
    min_purity: float | None = None,
    max_purity: float | None = None,
    hla_a_cn: float = 1.0,
) -> None:
    """Materialize all distinct PURPLE output files described by ``manifest``."""
    out_dir = Path(manifest.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lo = round(max(0.05, purity - 0.04), 4) if min_purity is None else min_purity
    hi = round(min(1.0, purity + 0.04), 4) if max_purity is None else max_purity

    Path(manifest.purity_tsv).write_text(
        _lines(
            "purity\tnormFactor\tscore\tdiploidProportion\tploidy\tgender\tstatus\tpolyclonalProportion\t"
            "minPurity\tmaxPurity\tminPloidy\tmaxPloidy\twholeGenomeDuplication\tfitMethod\tqcStatus",
            f"{purity:.4f}\t1.0\t0.12\t0.78\t{ploidy:.2f}\tFEMALE\tNORMAL\t0.05\t"
            f"{lo:.4f}\t{hi:.4f}\t{ploidy - 0.15:.2f}\t{ploidy + 0.15:.2f}\tfalse\tNORMAL\t{qc_status}",
        ),
        encoding="utf-8",
    )
    Path(manifest.purity_range_tsv).write_text(
        _lines(
            "purity\tnormFactor\tscore\tdiploidProportion\tploidy\teventPenalty",
            f"{purity:.4f}\t1.0\t0.12\t0.78\t{ploidy:.2f}\t0.05",
            f"{max(0.10, purity - 0.12):.4f}\t1.1\t0.45\t0.60\t{ploidy + 0.8:.2f}\t0.40",
        ),
        encoding="utf-8",
    )
    Path(manifest.qc_file).write_text(
        _lines(
            f"QCStatus\t{qc_status}",
            "Method\tNORMAL",
            "CopyNumberSegments\t120",
            "UnsupportedCopyNumberSegments\t0",
            f"Purity\t{purity:.4f}",
            "AmberGender\tFEMALE",
            "CobaltGender\tFEMALE",
            "Contamination\t0.0010",
        ),
        encoding="utf-8",
    )
    Path(manifest.cnv_somatic_tsv).write_text(
        _lines(
            "chromosome\tstart\tend\tcopyNumber\tbafCount\tobservedBAF\tbaf\tsegmentStartSupport\tsegmentEndSupport\tmethod\tdepthWindowCount\tgcContent\tminStart\tmaxStart\tminorAlleleCopyNumber\tmajorAlleleCopyNumber",
            f"chr1\t1\t10000000\t{ploidy:.2f}\t100\t0.50\t0.50\tTELOMERE\tBND\tBAF_WEIGHTED\t1000\t0.42\t1\t1000\t1.00\t{ploidy - 1.0:.2f}",
            "chr6\t28000000\t34000000\t1.05\t80\t0.92\t0.92\tBND\tBND\tBAF_WEIGHTED\t600\t0.44\t28000000\t28001000\t0.05\t1.00",
        ),
        encoding="utf-8",
    )
    Path(manifest.cnv_gene_tsv).write_text(
        _lines(
            "chromosome\tstart\tend\tgene\tminCopyNumber\tmaxCopyNumber\tsomaticRegions\ttranscriptId\tminMinorAlleleCopyNumber",
            f"chr6\t29941260\t29945884\tHLA-A\t{hla_a_cn:.2f}\t{hla_a_cn:.2f}\t1\tENST00000376809\t0.05",
            "chr15\t44711477\t44718877\tB2M\t2.00\t2.00\t1\tENST00000558401\t1.00",
        ),
        encoding="utf-8",
    )
    if manifest.somatic_vcf_gz is not None:
        Path(manifest.somatic_vcf_gz).write_bytes(
            gzip.compress(
                _lines(
                    "##fileformat=VCFv4.2",
                    f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{manifest.normal_sample}\t{manifest.tumor_sample}",
                    "chr7\t140753336\t.\tA\tT\t.\tPASS\tPURPLE_CN=2.0\tGT:AD:DP\t0/0:40,0:40\t0/1:30,20:50",
                ).encode("utf-8")
            )
        )
    if manifest.sv_vcf_gz is not None:
        Path(manifest.sv_vcf_gz).write_bytes(
            gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        )
    (out_dir / "hmf_output_manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Criterion 1: Shared versioned manifest, pinned images, command flags & refusal
# ---------------------------------------------------------------------------
def test_versioned_hmf_bundle_pinned_images_and_setup_validation(tmp_path):
    # Registry pins versioned BioContainers images (never ubuntu:22.04 base OS)
    for tool_name, expected_ver in (
        ("amber", "4.0.1"),
        ("cobalt", "1.16"),
        ("purple", "4.0.2"),
        ("lilac", "2.0.1"),
    ):
        target = TOOL_TARGETS[tool_name]
        assert target.target_version == expected_ver
        assert target.container_image.startswith(f"quay.io/biocontainers/hmftools-{tool_name}:")
        assert "ubuntu" not in target.container_image

    # Reject base-OS container images and incompatible HMF tool versions
    with pytest.raises(ValueError, match="base OS"):
        HmfToolVersions(purple_image="ubuntu:22.04")
    with pytest.raises(ValueError, match="requires AMBER >= 4.0"):
        HmfToolVersions(amber="3.9.0", purple="4.0.2")
    with pytest.raises(ValueError, match="requires COBALT >= 1.15"):
        HmfToolVersions(cobalt="1.11", purple="4.0.2")
    with pytest.raises(ValueError, match="Incompatible HMF resource bundle"):
        HmfToolVersions(resource_bundle_version="2.0.0", purple="4.0.2")

    # Complete local GRCh38 resource bundle discovers & validates cleanly, round-trips JSON
    bundle = _create_complete_hmf_resources(tmp_path / "good38", build="GRCh38")
    assert bundle.schema == HMF_BUNDLE_SCHEMA
    assert HmfBundleManifest.from_json(bundle.to_json()) == bundle
    val_ok = validate_hmf_setup(bundle, check_files_exist=True, require_lilac_resources=True, require_driver_panel=True)
    assert val_ok.ok is True and val_ok.errors == ()

    # Refuse incomplete setup BEFORE provisioning (missing .dict, missing loci, missing ensembl CSV, build mismatch)
    Path(bundle.resources.reference_dict or "").unlink()
    with pytest.raises(ValueError, match="reference_dict"):
        validate_hmf_setup(bundle, check_files_exist=True)

    # Restore .dict, break ensembl_gene_data.csv
    Path(bundle.resources.reference_dict or "").write_text("@HD\tVN:1.6\n", encoding="utf-8")
    (Path(bundle.resources.ensembl_data_dir) / "ensembl_gene_data.csv").unlink()
    with pytest.raises(ValueError, match="ensembl_gene_data.csv"):
        validate_hmf_setup(bundle, check_files_exist=True)

    # Refuse GRCh37 resource paired with GRCh38 genome build
    bad_build_res = HmfResourceBundle(
        genome_build="GRCh38",
        reference_fasta=bundle.resources.reference_fasta,
        amber_loci=str(tmp_path / "GermlineHetPon.37.vcf.gz"),
        gc_profile=bundle.resources.gc_profile,
        ensembl_data_dir=bundle.resources.ensembl_data_dir,
    )
    res_check = validate_hmf_setup(bad_build_res, check_files_exist=False, raise_on_error=False)
    assert res_check.ok is False
    assert any("appears to target GRCh37" in e for e in res_check.errors)

    # Refuse GRCh37 .fai contig lengths paired with declared GRCh38 build
    bad_fai_root = tmp_path / "bad_fai"
    b37_bundle = _create_complete_hmf_resources(bad_fai_root, build="GRCh37")
    mismatched_fai = HmfResourceBundle(
        genome_build="GRCh38",
        reference_fasta=b37_bundle.resources.reference_fasta,
        reference_fai=b37_bundle.resources.reference_fai,
        reference_dict=b37_bundle.resources.reference_dict,
        amber_loci=bundle.resources.amber_loci,
        gc_profile=bundle.resources.gc_profile,
        ensembl_data_dir=bundle.resources.ensembl_data_dir,
    )
    res_fai = validate_hmf_setup(mismatched_fai, check_files_exist=True, raise_on_error=False)
    assert res_fai.ok is False
    assert any("matches GRCh37 contig lengths" in e for e in res_fai.errors)


def test_shared_command_builders_exact_flags_and_modes():
    amber_cmd = build_amber_command(
        tumor_name="T1",
        normal_name="N1",
        tumor_bam="/data/T1.cram",
        normal_bam="/data/N1.cram",
        ref_genome="/ref/GRCh38.fa",
        ref_genome_version="38",
        loci="/hmf/GermlineHetPon.38.vcf.gz",
        output_dir="/out/amber",
        threads=8,
        java_xmx_gb=12,
        min_mapping_quality=1,
        min_base_quality=13,
    )
    assert amber_cmd[:2] == ("AMBER", "-Xmx12G")
    assert "-reference" in amber_cmd and amber_cmd[amber_cmd.index("-reference") + 1] == "N1"
    assert "-tumor" in amber_cmd and amber_cmd[amber_cmd.index("-tumor") + 1] == "T1"
    assert "-loci" in amber_cmd and "-ref_genome_version" in amber_cmd
    assert "-min_mapping_quality" in amber_cmd and "-min_base_quality" in amber_cmd

    cobalt_jar_cmd = build_cobalt_command(
        tumor_name="T1",
        normal_name="N1",
        tumor_bam="/data/T1.cram",
        normal_bam="/data/N1.cram",
        ref_genome="/ref/GRCh38.fa",
        ref_genome_version="GRCh38",
        gc_profile="/hmf/GC_profile.1000bp.38.cnp",
        output_dir="/out/cobalt",
        threads=8,
        java_xmx_gb=12,
        jar_path="/work/cobalt.jar",
        pcf_gamma=100,
    )
    assert cobalt_jar_cmd[:4] == ("java", "-Xmx12G", "-jar", "/work/cobalt.jar")
    assert "-gc_profile" in cobalt_jar_cmd and "-pcf_gamma" in cobalt_jar_cmd

    purple_with_vcf = build_purple_command(
        tumor_name="T1",
        normal_name="N1",
        amber_dir="/out/amber",
        cobalt_dir="/out/cobalt",
        gc_profile="/hmf/GC_profile.1000bp.38.cnp",
        ref_genome="/ref/GRCh38.fa",
        ref_genome_version="38",
        ensembl_data_dir="/hmf/ensembl",
        output_dir="/out/purple",
        threads=16,
        java_xmx_gb=24,
        driver_gene_panel="/hmf/DriverGenePanel.38.tsv",
        somatic_hotspots="/hmf/KnownHotspots.somatic.38.vcf.gz",
        somatic_vcf="/out/mutect2.vcf.gz",
        somatic_sv_vcf="/out/manta.sv.vcf.gz",
        somatic_mode="with_somatic_vcf",
    )
    assert purple_with_vcf[:2] == ("PURPLE", "-Xmx24G")
    assert "-somatic_vcf" in purple_with_vcf and "-somatic_sv_vcf" in purple_with_vcf
    assert "-amber" in purple_with_vcf and "-cobalt" in purple_with_vcf
    assert "-ensembl_data_dir" in purple_with_vcf and "-no_charts" in purple_with_vcf

    purple_no_sv = build_purple_command(
        tumor_name="T1",
        normal_name="N1",
        amber_dir="/out/amber",
        cobalt_dir="/out/cobalt",
        gc_profile="/hmf/GC_profile.1000bp.38.cnp",
        ref_genome="/ref/GRCh38.fa",
        ref_genome_version="38",
        ensembl_data_dir="/hmf/ensembl",
        output_dir="/out/purple",
        threads=16,
        somatic_vcf=None,
        somatic_mode="no_small_variant",
    )
    assert "-somatic_vcf" not in purple_no_sv

    # Cannot smuggle somatic_vcf when declaring no_small_variant mode
    with pytest.raises(ValueError, match="no_small_variant"):
        build_purple_command(
            tumor_name="T1",
            normal_name="N1",
            amber_dir="/out/amber",
            cobalt_dir="/out/cobalt",
            gc_profile="/hmf/gc.cnp",
            ref_genome="/ref/GRCh38.fa",
            ref_genome_version="38",
            ensembl_data_dir="/hmf/ensembl",
            output_dir="/out/purple",
            threads=16,
            somatic_vcf="/out/unvalidated.vcf.gz",
            somatic_mode="no_small_variant",
        )

    lilac_cmd = build_lilac_command(
        sample_name="T1",
        ref_genome="/ref/GRCh38.fa",
        ref_genome_version="GRCh38",
        resource_dir="/hmf/lilac",
        output_dir="/out/lilac",
        threads=8,
        reference_bam="/data/N1.cram",
        tumor_bam="/data/T1.cram",
        gene_copy_number="/out/purple/T1.purple.cnv.gene.tsv",
    )
    assert lilac_cmd[:2] == ("LILAC", "-Xmx8G")
    assert lilac_cmd[lilac_cmd.index("-ref_genome_version") + 1] == "V38"
    assert lilac_cmd[lilac_cmd.index("-gene_copy_number") + 1] == "/out/purple/T1.purple.cnv.gene.tsv"


# ---------------------------------------------------------------------------
# Criteria 2, 4, 5: Two tumors, two timepoints, technical replicates,
# concurrent AMBER+COBALT under one budget, PURPLE barrier, LILAC & purity handoff
# ---------------------------------------------------------------------------
def test_two_tumors_two_timepoints_technical_replicates_and_concurrent_dag(tmp_path):
    bundle = _create_complete_hmf_resources(tmp_path / "res", build="GRCh38")
    manifest = PatientManifest(
        patient_id="PT_MULTI",
        genome_build="GRCh38",
        reference_fasta=bundle.resources.reference_fasta,
        annotation_gtf="gs://ref/gencode.v46.gtf",
        assays=(
            # Matched normal
            AssayInput(
                assay_id="norm_blood",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                specimen_id="NORM_BLOOD",
                aliquot_id="N_BLD_1",
                specimen_type="whole_blood",
                bam="gs://bucket/norm_blood.cram",
            ),
            # Tumor 1 (Primary lung, timepoint 1, technical replicate A)
            AssayInput(
                assay_id="lung_t0_repA",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                specimen_id="SPEC_LUNG_PRIMARY",
                aliquot_id="ALQ_LUNG_T0",
                site="lung_primary",
                timepoint="baseline",
                collection_order=1,
                fraction="unsorted_bulk",
                library_id="LIB_A",
                source_run_id="RUN_2026_01",
                specimen_type="fresh_frozen",
                bam="gs://bucket/lung_t0_repA.cram",
            ),
            # Tumor 1 technical replicate B (same specimen & aliquot, distinct library + source run!)
            AssayInput(
                assay_id="lung_t0_repB",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                specimen_id="SPEC_LUNG_PRIMARY",
                aliquot_id="ALQ_LUNG_T0",
                site="lung_primary",
                timepoint="baseline",
                collection_order=1,
                fraction="unsorted_bulk",
                library_id="LIB_B",
                source_run_id="RUN_2026_02",
                specimen_type="fresh_frozen",
                bam="gs://bucket/lung_t0_repB.cram",
            ),
            # Tumor 2 (Liver metastasis, timepoint 2, flow-sorted enriched fraction)
            AssayInput(
                assay_id="liver_t1_sorted",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                specimen_id="SPEC_LIVER_MET",
                aliquot_id="ALQ_LIVER_T1_EPCAM",
                site="liver_met",
                timepoint="progression",
                collection_order=2,
                fraction="epcam_flow_sorted_tumor",
                library_id="LIB_C",
                source_run_id="RUN_2026_03",
                specimen_type="fresh_frozen",
                bam="gs://bucket/liver_t1_sorted.cram",
            ),
            # Independent bulk RNA (must continue concurrently without blocking or waiting on HMF)
            AssayInput(
                assay_id="lung_t0_rna",
                platform="illumina",
                assay_type="bulk_rna",
                role="tumor",
                specimen_id="SPEC_LUNG_PRIMARY",
                site="lung_primary",
                timepoint="baseline",
                fastq_1="gs://bucket/rna_R1.fq.gz",
                fastq_2="gs://bucket/rna_R2.fq.gz",
            ),
        ),
    )

    # YAML round-trip MUST preserve specimen_id, collection_order, fraction, library_id, source_run_id
    # AND must NOT collapse technical replicates repA and repB!
    yaml_path = save_patient_manifest(manifest, tmp_path / "pt_multi.yaml")
    reloaded = load_patient_manifest(yaml_path)
    assert len(reloaded.assays) == 5
    reloaded_by_id = {a.assay_id: a for a in reloaded.assays}
    assert reloaded_by_id["lung_t0_repA"].library_id == "LIB_A"
    assert reloaded_by_id["lung_t0_repB"].library_id == "LIB_B"
    assert reloaded_by_id["liver_t1_sorted"].collection_order == 2
    assert reloaded_by_id["liver_t1_sorted"].fraction == "epcam_flow_sorted_tumor"

    # Pair resolution preserves ordering (collection_order 1 before 2) and all specimen metadata
    pairs = resolve_hmf_specimen_pairs(reloaded)
    assert len(pairs) == 3
    assert [p.tumor_assay_id for p in pairs] == ["lung_t0_repA", "lung_t0_repB", "liver_t1_sorted"]
    assert pairs[0].library_id == "LIB_A" and pairs[0].source_run_id == "RUN_2026_01"
    assert pairs[1].library_id == "LIB_B" and pairs[1].source_run_id == "RUN_2026_02"
    assert pairs[2].site == "liver_met" and pairs[2].collection_order == 2 and pairs[2].fraction == "epcam_flow_sorted_tumor"
    assert len({p.pair_id for p in pairs}) == 3

    # Compile workflow with explicit HMF bundle validation + shared compute budget + handoff_root
    budget = plan_hmf_compute_budget(total_cpus=16, total_memory_gb=32)
    assert budget.amber_cpus + budget.cobalt_cpus == 16
    assert budget.amber_memory_gb + budget.cobalt_memory_gb == 32
    assert budget.amber_java_xmx_gb < budget.amber_memory_gb

    wf = compile_manifest_to_workflow(
        reloaded,
        output=str(tmp_path / "wf_out"),
        run_name="hmf-multi",
        runtime=BackendRuntimeConfig(backend="local", handoff_root="/workspace/published"),
        hmf_bundle=bundle,
        validate_hmf=True,
        hmf_compute_budget=budget,
    )
    by_id = wf.stage_map()
    waves = wf.execution_waves()
    wave_index = {st.stage_id: idx for idx, wave in enumerate(waves) for st in wave}

    # Verify ALL THREE tumor entries (2 tumors / 2 timepoints / 2 technical replicates) get distinct HMF chains!
    expected_slugs = (
        "illumina_wgs_lung_t0_repa",
        "illumina_wgs_lung_t0_repb",
        "illumina_wgs_liver_t1_sorted",
    )
    seen_purple_dirs: set[str] = set()
    for slug in expected_slugs:
        amber_st = by_id[f"amber_{slug}"]
        cobalt_st = by_id[f"cobalt_{slug}"]
        purple_st = by_id[f"purple_{slug}"]
        lilac_st = by_id[f"lilac_{slug}"]

        # Pinned BioContainers images (never ubuntu:22.04)
        assert "hmftools-amber:4.0.1" in amber_st.container_image
        assert "hmftools-cobalt:1.16" in cobalt_st.container_image
        assert "hmftools-purple:4.0.2" in purple_st.container_image
        assert "hmftools-lilac:2.0.1" in lilac_st.container_image

        # AMBER and COBALT run CONCURRENTLY in the same wave under one combined budget!
        assert wave_index[amber_st.stage_id] == wave_index[cobalt_st.stage_id] == 0
        assert amber_st.resources.min_cpu + cobalt_st.resources.min_cpu <= budget.total_cpus
        assert amber_st.resources.min_memory_gb + cobalt_st.resources.min_memory_gb <= budget.total_memory_gb

        # PURPLE barrier: starts ONLY after AMBER, COBALT, and selected callers
        assert amber_st.stage_id in purple_st.depends_on
        assert cobalt_st.stage_id in purple_st.depends_on
        assert wave_index[purple_st.stage_id] > wave_index[amber_st.stage_id]
        assert wave_index[purple_st.stage_id] > wave_index[cobalt_st.stage_id]

        # Distinct PURPLE output levels declared explicitly
        assert {"purity_tsv", "purity_range_tsv", "qc", "cnv_somatic", "gene_cn", "somatic_vcf", "sv_vcf"} <= set(
            purple_st.outputs
        )
        assert len(set(purple_st.outputs.values())) == len(purple_st.outputs)
        seen_purple_dirs.add(purple_st.params["purple_output_dir"])

        # LILAC receives THIS specimen's exact PURPLE gene copy-number file!
        assert purple_st.stage_id in lilac_st.depends_on
        assert lilac_st.inputs["gene_copy_number"] == purple_st.outputs["gene_cn"]
        assert "-gene_copy_number" in lilac_st.command_template

    assert len(seen_purple_dirs) == 3

    # Independent RNA & alignment-QC stages run concurrently in Wave 0 alongside AMBER & COBALT;
    # DNA somatic callers wait on their specimen's pre-call alignment QC stage in Wave 1.
    assert wave_index["star_lung_t0_rna"] == 0
    assert wave_index["piscem_lung_t0_rna"] == 0
    assert wave_index["qc_alignment_illumina_wgs_lung_t0_repa"] == 0
    assert wave_index["qc_alignment_illumina_wgs_liver_t1_sorted"] == 0
    assert wave_index["snv_illumina_wgs_lung_t0_repa"] == 1
    assert wave_index["sv_manta_illumina_wgs_liver_t1_sorted"] == 1

    # Handoff plan & rendered runplz script are 100% valid with zero collisions!
    links = plan_handoff(
        {s.stage_id: s.to_dict() for s in wf.stages},
        wf.runtime.handoff_root,
        wf.metadata["run_id"],
    )
    assert "purple_illumina_wgs_liver_t1_sorted" in links
    assert "lilac_illumina_wgs_liver_t1_sorted" in links["purple_illumina_wgs_liver_t1_sorted"]["files"]
    script = render_multicontainer_runplz_script(wf)
    ast.parse(script)

    # Materialize synthetic PURPLE outputs for all 3 pairs and verify scoped purity evidence & LILAC handoff!
    manifests_raw = wf.metadata["hmf_manifests"]
    assert len(manifests_raw) == 3
    out_manifests = [HmfOutputManifest.from_dict(m) for m in manifests_raw]
    out_root = tmp_path / "synthetic_run"
    purities = (0.42, 0.44, 0.88)
    for m, pur in zip(out_manifests, purities, strict=True):
        abs_m = HmfOutputManifest.for_pair(
            next(p for p in pairs if p.pair_id == m.pair_id),
            purple_dir=out_root / m.output_dir,
            somatic_mode=m.somatic_mode,
        )
        _write_synthetic_purple_outputs(abs_m, purity=pur, ploidy=2.2, hla_a_cn=1.0 if pur < 0.5 else 0.2)
        assert abs_m.verify_outputs_exist() == ()
        parsed = parse_purple_outputs(abs_m)
        assert parsed.purity == pytest.approx(pur)
        assert len(parsed.purity_alternatives) == 2
        assert parsed.segment_count == 2
        assert parsed.gene_count == 2
        assert "HLA-A" in parsed.hla_gene_copy_numbers
        assert parsed.somatic_variant_count == 1
        # LILAC handoff rejects cross-specimen pair
        handoff_obj = abs_m.lilac_handoff()
        other_pair = next(p for p in pairs if p.pair_id != m.pair_id)
        with pytest.raises(ValueError, match="does not match target specimen"):
            handoff_obj.verify_matches_pair(other_pair)

    # Scoped purity evidence keeps SPEC_LUNG_PRIMARY (2 technical replicates) separate from SPEC_LIVER_MET!
    scoped_records = build_scoped_purity_evidence_records(
        [
            HmfOutputManifest.for_pair(
                next(p for p in pairs if p.pair_id == m.pair_id),
                purple_dir=out_root / m.output_dir,
                somatic_mode=m.somatic_mode,
            )
            for m in out_manifests
        ]
    )
    assert set(scoped_records) == {"SPEC_LUNG_PRIMARY", "SPEC_LIVER_MET"}
    assert len(scoped_records["SPEC_LUNG_PRIMARY"].estimates) == 2
    assert len(scoped_records["SPEC_LIVER_MET"].estimates) == 1
    sel_lung = select_purity_for_dna_ccf(scoped_records["SPEC_LUNG_PRIMARY"], target_aliquot_id="ALQ_LUNG_T0")
    assert sel_lung.status == "matched_dna_aliquot"
    assert sel_lung.selected_purity in (pytest.approx(0.42), pytest.approx(0.44))
    sel_liver = select_purity_for_dna_ccf(
        scoped_records["SPEC_LIVER_MET"],
        target_fraction="epcam_flow_sorted_tumor",
        target_timepoint="progression",
    )
    assert sel_liver.status == "matched_dna_aliquot"
    assert sel_liver.selected_purity == pytest.approx(0.88)


# ---------------------------------------------------------------------------
# Criterion 2 & 5: Mismatched inputs & ambiguous pairs refused
# ---------------------------------------------------------------------------
def test_mismatched_inputs_and_ambiguous_pairs_rejected():
    # 1. Ambiguous two normals in same modality without matched_normal_id -> REJECT
    ambig_manifest = PatientManifest(
        patient_id="PT_AMBIG",
        assays=(
            AssayInput("n_blood", "illumina", "wgs", "normal", bam="gs://b/n_blood.bam"),
            AssayInput("n_skin", "illumina", "wgs", "normal", bam="gs://b/n_skin.bam"),
            AssayInput("t_1", "illumina", "wgs", "tumor", bam="gs://b/t1.bam"),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous matched normal"):
        resolve_hmf_specimen_pairs(ambig_manifest)

    # Disambiguating with explicit matched_normal_id succeeds cleanly!
    disambig_manifest = PatientManifest(
        patient_id="PT_AMBIG",
        assays=(
            AssayInput("n_blood", "illumina", "wgs", "normal", bam="gs://b/n_blood.bam"),
            AssayInput("n_skin", "illumina", "wgs", "normal", bam="gs://b/n_skin.bam"),
            AssayInput("t_1", "illumina", "wgs", "tumor", matched_normal_id="n_blood", bam="gs://b/t1.bam"),
        ),
    )
    resolved = resolve_hmf_specimen_pairs(disambig_manifest)
    assert len(resolved) == 1 and resolved[0].normal_assay_id == "n_blood"

    # 2. Reference build mismatch (GRCh37 header vs GRCh38 manifest) -> REJECT
    base_m = PatientManifest(
        patient_id="PT_MIS",
        genome_build="GRCh38",
        assays=(
            AssayInput("t_1", "illumina", "wgs", "tumor", bam="gs://b/t1.bam"),
            AssayInput("n_1", "illumina", "wgs", "normal", bam="gs://b/n1.bam"),
        ),
    )
    hdr_38_t = AlignmentHeaderSummary(contigs={"chr1": 248956422}, read_groups=("@RG\tID:1\tSM:T1",))
    hdr_37_n = AlignmentHeaderSummary(contigs={"1": 249250621}, read_groups=("@RG\tID:2\tSM:N1",))
    with pytest.raises(ValueError, match="matches GRCh37"):
        resolve_hmf_specimen_pairs(base_m, alignment_headers={"t_1": hdr_38_t, "n_1": hdr_37_n})

    # 3. Contig chr-prefix mismatch between tumor (chr1) and normal (1) -> REJECT
    hdr_no_chr_n = AlignmentHeaderSummary(contigs={"1": 248956422}, read_groups=("@RG\tID:2\tSM:N1",))
    with pytest.raises(ValueError, match="Contig naming mismatch"):
        resolve_hmf_specimen_pairs(base_m, alignment_headers={"t_1": hdr_38_t, "n_1": hdr_no_chr_n})

    # 4. Tumor == normal @RG SM swap -> REJECT
    hdr_swap_n = AlignmentHeaderSummary(contigs={"chr1": 248956422}, read_groups=("@RG\tID:2\tSM:T1",))
    with pytest.raises(ValueError, match="same sample identity"):
        resolve_hmf_specimen_pairs(base_m, alignment_headers={"t_1": hdr_38_t, "n_1": hdr_swap_n})

    # 5. Cross-patient identity mismatch -> REJECT
    with pytest.raises(ValueError, match="Patient identity mismatch"):
        resolve_hmf_specimen_pairs(
            base_m,
            sample_identities={
                "t_1": {"patient_id": "PT_MIS", "sample_name": "T1"},
                "n_1": {"patient_id": "OTHER_PATIENT", "sample_name": "N1"},
            },
        )

    # 6. Duplicate indistinguishable tumor pair pointing to identical BAM without replicate keys -> REJECT
    dup_m = PatientManifest(
        patient_id="PT_DUP",
        assays=(
            AssayInput("t_a", "illumina", "wgs", "tumor", specimen_id="S1", aliquot_id="A1", bam="gs://b/same.bam"),
            AssayInput("t_b", "illumina", "wgs", "tumor", specimen_id="S1", aliquot_id="A1", bam="gs://b/same.bam"),
            AssayInput("n_1", "illumina", "wgs", "normal", bam="gs://b/norm.bam"),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous duplicate tumor pair"):
        resolve_hmf_specimen_pairs(dup_m)


# ---------------------------------------------------------------------------
# Criterion 3 & 5: Caller depth/AD validation (Mutect2, PacBio DeepSomatic,
# Parabricks DeepSomatic), no invented depths, no_small_variant mode & HiFi bench
# ---------------------------------------------------------------------------
def test_somatic_vcf_depth_validation_pacbio_parabricks_and_no_small_variant_mode(tmp_path):
    # 1. Valid paired Mutect2 VCF with tumor + normal AD & DP
    mutect_vcf = tmp_path / "mutect2.vcf.gz"
    mutect_vcf.write_bytes(
        gzip.compress(
            _lines(
                "##fileformat=VCFv4.2",
                "##GATKCommandLine=<ID=Mutect2>",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORM\tTUM",
                "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AD:DP\t0/0:45,0:45\t0/1:32,28:60",
                "chr17\t7674220\t.\tG\tA\t.\tPASS\t.\tGT:AD:DP\t0/0:50,0:50\t0/1:20,30:50",
            ).encode("utf-8")
        )
    )
    rep_m2 = validate_somatic_vcf_depths(mutect_vcf, tumor_sample="TUM", normal_sample="NORM")
    assert rep_m2.caller_profile == "mutect2"
    assert rep_m2.usable_for_purple_somatic is True
    assert rep_m2.normal_column_present is True
    assert rep_m2.missing_normal_depth_records == 0
    assert rep_m2.recommended_purple_mode == "with_somatic_vcf"
    sel_vcf, sel_mode, _ = resolve_purple_somatic_vcf_input(mutect_vcf, tumor_sample="TUM", normal_sample="NORM")
    assert sel_vcf == str(mutect_vcf.resolve()) and sel_mode == "with_somatic_vcf"

    # 2. PacBio HiFi DeepSomatic single-sample VCF (omits normal column / depth!)
    pacbio_ds_vcf = tmp_path / "pacbio_deepsomatic.vcf"
    pacbio_ds_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "##source=DeepSomatic_PACBIO_v1.9.0",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829",
            "chr7\t140753336\t.\tA\tT\t35.2\tPASS\t.\tGT:GQ:DP:AD:VAF\t0/1:35:58:28,30:0.517",
        ),
        encoding="utf-8",
    )
    rep_pb = validate_somatic_vcf_depths(pacbio_ds_vcf, tumor_sample="COLO829", normal_sample="COLO829BL")
    assert rep_pb.caller_profile == "deepsomatic_pacbio"
    assert rep_pb.normal_column_present is False
    assert rep_pb.usable_for_purple_somatic is False
    assert rep_pb.recommended_purple_mode == "reject"
    # Fail closed by default — never invent normal depths!
    with pytest.raises(ValueError, match="never inventing missing depths"):
        resolve_purple_somatic_vcf_input(pacbio_ds_vcf, tumor_sample="COLO829", normal_sample="COLO829BL")

    # Explicit documented no_small_variant mode omits -somatic_vcf cleanly
    no_sv_vcf, no_sv_mode, no_sv_rep = resolve_purple_somatic_vcf_input(
        pacbio_ds_vcf,
        tumor_sample="COLO829",
        normal_sample="COLO829BL",
        allow_no_small_variant_mode=True,
    )
    assert no_sv_vcf is None and no_sv_mode == "no_small_variant"
    assert no_sv_rep is not None and no_sv_rep.recommended_purple_mode == "no_small_variant"

    # Validated count source path substitutes verified paired counts without inventing anything
    vc_vcf, vc_mode, vc_rep = resolve_purple_somatic_vcf_input(
        pacbio_ds_vcf,
        validated_count_source=mutect_vcf,
        tumor_sample="TUM",
        normal_sample="NORM",
    )
    assert vc_vcf == str(mutect_vcf.resolve()) and vc_mode == "validated_count_source"
    assert vc_rep is not None and vc_rep.usable_for_purple_somatic is True

    # 3. Parabricks DeepSomatic checked SEPARATELY: two-sample header where normal DP/AD are '.' (missing!)
    pbx_missing_vcf = tmp_path / "parabricks_deepsomatic_missing_norm.vcf"
    pbx_missing_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "##ParabricksCommandLine=pbrun deepsomatic --mode pacbio",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829\tCOLO829BL",
            "chr7\t140753336\t.\tA\tT\t40.0\tPASS\t.\tGT:DP:AD\t0/1:60:29,31\t./.:.:.,.",
        ),
        encoding="utf-8",
    )
    rep_pbx_bad = validate_somatic_vcf_depths(pbx_missing_vcf, tumor_sample="COLO829", normal_sample="COLO829BL")
    assert rep_pbx_bad.caller_profile == "deepsomatic_parabricks"
    assert rep_pbx_bad.normal_column_present is True
    assert rep_pbx_bad.missing_normal_depth_records == 1
    assert rep_pbx_bad.usable_for_purple_somatic is False
    assert any("Parabricks DeepSomatic VCF validated separately" in w for w in rep_pbx_bad.warnings)

    # Parabricks DeepSomatic with populated paired AD/DP passes separately
    pbx_good_vcf = tmp_path / "parabricks_deepsomatic_valid.vcf"
    pbx_good_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "##ParabricksCommandLine=pbrun deepsomatic --mode shortread",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829\tCOLO829BL",
            "chr7\t140753336\t.\tA\tT\t40.0\tPASS\t.\tGT:DP:AD\t0/1:60:29,31\t0/0:45:45,0",
        ),
        encoding="utf-8",
    )
    rep_pbx_good = validate_somatic_vcf_depths(pbx_good_vcf, tumor_sample="COLO829", normal_sample="COLO829BL")
    assert rep_pbx_good.caller_profile == "deepsomatic_parabricks"
    assert rep_pbx_good.usable_for_purple_somatic is True

    # 4. Missing/corrupt tumor depth is rejected even if allow_no_small_variant_mode=True
    corrupt_vcf = tmp_path / "corrupt_tumor.vcf"
    corrupt_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUM\tNORM",
            "chr1\t1000\t.\tA\tG\t.\tPASS\t.\tGT:DP:AD\t0/1:0:.\t0/0:40:40,0",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing valid tumor"):
        resolve_purple_somatic_vcf_input(corrupt_vcf, tumor_sample="TUM", normal_sample="NORM", allow_no_small_variant_mode=True)


def test_hifi_specific_segmentation_config_and_independent_benchmark(tmp_path):
    hifi_cfg = HmfSegmentationConfig.default_for_platform("pacbio_hifi")
    ilmn_cfg = HmfSegmentationConfig.default_for_platform("illumina")
    assert hifi_cfg.profile == "pacbio_hifi_wgs" and hifi_cfg.cobalt_pcf_gamma == 100
    assert ilmn_cfg.profile == "illumina_wgs_default" and ilmn_cfg.cobalt_pcf_gamma is None

    hifi_segs = tmp_path / "hifi.purple.cnv.somatic.tsv"
    ref_segs = tmp_path / "ilmn.purple.cnv.somatic.tsv"
    hifi_segs.write_text(
        _lines(
            "chromosome\tstart\tend\tcopyNumber\tminorAlleleCopyNumber",
            "chr1\t1\t5000000\t2.05\t1.00",
            "chr1\t5000001\t10000000\t1.98\t0.98",
            "chr6\t28000000\t34000000\t1.08\t0.04",
        ),
        encoding="utf-8",
    )
    ref_segs.write_text(
        _lines(
            "chromosome\tstart\tend\tcopyNumber\tminorAlleleCopyNumber",
            "chr1\t1\t10000000\t2.00\t1.00",
            "chr6\t28000000\t34000000\t1.02\t0.02",
        ),
        encoding="utf-8",
    )
    bench = benchmark_hifi_segmentation(
        hifi_segs,
        ref_segs,
        specimen_id="COLO829_HIFI",
        cobalt_pcf_gamma=hifi_cfg.cobalt_pcf_gamma,
    )
    assert bench.profile == "pacbio_hifi_wgs"
    assert bench.cobalt_pcf_gamma == 100
    assert bench.hifi_segment_count == 3 and bench.reference_segment_count == 2
    assert bench.fragmentation_ratio == pytest.approx(1.5)
    assert bench.total_cn_mae < 0.06
    assert bench.cn_state_concordance == pytest.approx(1.0)
    assert bench.loh_concordance == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Criterion 1, 3, 4: Runner end-to-end concurrent AMBER+COBALT, fail-closed depth
# check, explicit no_small_variant mode, LILAC copy-number handoff & receipts
# ---------------------------------------------------------------------------
def test_runner_concurrent_amber_cobalt_depth_gate_lilac_handoff_and_receipt(tmp_path, monkeypatch):
    bundle = _create_complete_hmf_resources(tmp_path / "hmf_env", build="GRCh38")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invocations_log = tmp_path / "java_calls.jsonl"
    rendezvous_dir = tmp_path / "rendezvous"
    rendezvous_dir.mkdir()

    # Fake samtools returning @RG SM tags, indexing, and slicing cleanly
    samtools_shim = bin_dir / "samtools"
    samtools_shim.write_text(
        """#!/usr/bin/env python3
import pathlib, sys
args = sys.argv[1:]
if args[0] == "view" and "-H" in args:
    target = args[-1]
    sm = "COLO829_T" if "tumor" in target else "COLO829_N"
    print("@HD\\tVN:1.6\\tSO:coordinate")
    print("@SQ\\tSN:chr6\\tLN:170805979")
    print(f"@RG\\tID:{sm}\\tSM:{sm}")
elif args[0] == "view":
    out_p = args[args.index("-o") + 1]
    pathlib.Path(out_p).write_bytes(b"SLICE_BAM" * 200)
elif args[0] == "index":
    pathlib.Path(args[-1] + ".bai").write_bytes(b"BAI")
elif args[0] == "dict":
    out_p = args[args.index("-o") + 1]
    pathlib.Path(out_p).write_text("@HD\\tVN:1.6\\n", encoding="utf-8")
elif args[0] == "faidx":
    pathlib.Path(args[-1] + ".fai").write_text("chr1\\t248956422\\t6\\t8\\t9\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    samtools_shim.chmod(0o755)

    # Fake java shim that verifies AMBER and COBALT run CONCURRENTLY via a filesystem rendezvous
    # before writing valid HMF outputs for AMBER, COBALT, PURPLE, and LILAC!
    java_shim = bin_dir / "java"
    java_shim.write_text(
        f"""#!/usr/bin/env python3
import gzip, json, pathlib, sys, time
args = sys.argv[1:]
jar = pathlib.Path(args[args.index("-jar") + 1]).name
out_dir = pathlib.Path(args[args.index("-output_dir") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
rv = pathlib.Path({str(rendezvous_dir)!r})

if jar in ("amber.jar", "cobalt.jar"):
    # Proves AMBER and COBALT run concurrently: each creates its marker and waits for the peer!
    (rv / f"{{jar}}.started").write_text("1", encoding="utf-8")
    peer = "cobalt.jar.started" if jar == "amber.jar" else "amber.jar.started"
    deadline = time.time() + 5.0
    while not (rv / peer).is_file() and time.time() < deadline:
        time.sleep(0.02)
    assert (rv / peer).is_file(), f"{{jar}} did not observe concurrent peer {{peer}}"
    tum = args[args.index("-tumor") + 1]
    if jar == "amber.jar":
        (out_dir / f"{{tum}}.amber.baf.tsv.gz").write_bytes(gzip.compress(b"chromosome\\tposition\\n"))
        (out_dir / f"{{tum}}.amber.qc").write_text("QCStatus\\tPASS\\n", encoding="utf-8")
    else:
        (out_dir / f"{{tum}}.cobalt.ratio.tsv.gz").write_bytes(gzip.compress(b"chromosome\\tposition\\n"))
elif jar == "purple.jar":
    tum = args[args.index("-tumor") + 1]
    (out_dir / f"{{tum}}.purple.purity.tsv").write_text(
        "purity\\tnormFactor\\tscore\\tdiploidProportion\\tploidy\\tgender\\tstatus\\tpolyclonalProportion\\tminPurity\\tmaxPurity\\tqcStatus\\n"
        "0.74\\t1.0\\t0.1\\t0.8\\t2.0\\tFEMALE\\tNORMAL\\t0.05\\t0.70\\t0.78\\tPASS\\n",
        encoding="utf-8",
    )
    (out_dir / f"{{tum}}.purple.purity.range.tsv").write_text("purity\\tploidy\\tscore\\n0.74\\t2.0\\t0.1\\n", encoding="utf-8")
    (out_dir / f"{{tum}}.purple.qc").write_text("QCStatus\\tPASS\\nPurity\\t0.74\\n", encoding="utf-8")
    (out_dir / f"{{tum}}.purple.cnv.somatic.tsv").write_text("chromosome\\tstart\\tend\\tcopyNumber\\nchr6\\t28000000\\t34000000\\t1.0\\n", encoding="utf-8")
    (out_dir / f"{{tum}}.purple.cnv.gene.tsv").write_text("chromosome\\tstart\\tend\\tgene\\tminCopyNumber\\tmaxCopyNumber\\nchr6\\t29941260\\t29945884\\tHLA-A\\t1.0\\t1.0\\n", encoding="utf-8")
elif jar.startswith("lilac"):
    sample = args[args.index("-sample") + 1]
    (out_dir / f"{{sample}}.lilac.tsv").write_text("Allele\\tRefTotal\\tTumorTotal\\tTumorCopyNumber\\nA*01:01\\t50\\t40\\t1.0\\n", encoding="utf-8")

with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"jar": jar, "args": args}}) + "\\n")
""",
        encoding="utf-8",
    )
    java_shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    tum_bam = tmp_path / "tumor.bam"
    norm_bam = tmp_path / "normal.bam"
    tum_bam.write_bytes(b"BAM")
    norm_bam.write_bytes(b"BAM")

    # Single-sample PacBio DeepSomatic VCF missing normal depth
    pb_vcf = tmp_path / "pb_deepsomatic.vcf"
    pb_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "##source=DeepSomatic_PACBIO",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829_T",
            "chr7\t140753336\t.\tA\tT\t40\tPASS\t.\tGT:DP:AD\t0/1:50:25,25",
        ),
        encoding="utf-8",
    )

    # Pre-populate dummy JARs in work_dir so download_file runs 100% offline!
    def _seed_jars(out_root: Path) -> None:
        wdir = out_root / "_work"
        wdir.mkdir(parents=True, exist_ok=True)
        for jname in ("amber.jar", "cobalt.jar", "purple.jar", "lilac_v2.0.1.jar"):
            (wdir / jname).write_bytes(b"JAR")

    # 1. Fail-closed when missing normal depth and allow_hmf_no_small_variant=False
    fail_out = tmp_path / "run_fail_closed"
    _seed_jars(fail_out)
    plan_fail = build_plan(
        PipelineInputs(
            sample="COLO829",
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            reference_fasta=bundle.resources.reference_fasta,
            existing_vcf=str(pb_vcf),
            hmf_resources_dir=str(tmp_path / "hmf_env" / "hmf_res"),
            allow_hmf_no_small_variant=False,
        ),
        output=str(fail_out),
        tools=("purple",),
        backend="local",
    )
    script_txt = render_runplz_script(plan_fail)
    ast.parse(script_txt)
    assert "build_amber_command" in script_txt and "build_purple_command" in script_txt
    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_pipeline(plan_fail, execute=True, fail_fast=False)
    fail_manifest = json.loads((fail_out / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert fail_manifest["stages"]["purple"]["status"] == "error"
    assert "failed HMF depth/AD validation" in fail_manifest["stages"]["purple"]["error"]

    # 2. Explicit allow_hmf_no_small_variant=True runs AMBER+COBALT concurrently, omits -somatic_vcf,
    # writes distinct receipt/manifest, hands PURPLE gene CN to LILAC, and feeds assemble_vaxrank_inputs!
    for f in rendezvous_dir.glob("*"):
        f.unlink()
    invocations_log.unlink(missing_ok=True)
    ok_out = tmp_path / "run_ok"
    _seed_jars(ok_out)
    plan_ok = build_plan(
        PipelineInputs(
            sample="COLO829",
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            reference_fasta=bundle.resources.reference_fasta,
            existing_vcf=str(pb_vcf),
            hmf_resources_dir=str(tmp_path / "hmf_env" / "hmf_res"),
            allow_hmf_no_small_variant=True,
        ),
        output=str(ok_out),
        tools=("purple", "lilac"),
        backend="local",
    )
    res_ok = run_pipeline(plan_ok, execute=True, fail_fast=True)
    assert res_ok.returncode == 0
    calls = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines()]
    by_jar = {c["jar"]: c["args"] for c in calls}
    assert {"amber.jar", "cobalt.jar", "purple.jar", "lilac_v2.0.1.jar"} <= set(by_jar)
    assert "-somatic_vcf" not in by_jar["purple.jar"]
    assert "-gene_copy_number" in by_jar["lilac_v2.0.1.jar"]
    assert by_jar["lilac_v2.0.1.jar"][by_jar["lilac_v2.0.1.jar"].index("-gene_copy_number") + 1].endswith(
        "COLO829_T.purple.cnv.gene.tsv"
    )

    # Verify structured HMF output manifest & run receipt (peak resources, timings, wall time)
    rcpt = HmfRunReceipt.from_json((ok_out / "purple" / "hmf_run_receipt.json").read_text(encoding="utf-8"))
    assert rcpt.schema == HMF_RUN_RECEIPT_SCHEMA
    assert rcpt.outputs.schema == HMF_OUTPUT_MANIFEST_SCHEMA
    assert rcpt.somatic_mode == "no_small_variant"
    assert rcpt.outputs.somatic_vcf_gz is None
    assert set(rcpt.stage_timings_s) == {"amber", "cobalt", "purple"}
    assert rcpt.total_wall_time_s >= 0.0 and rcpt.peak_rss_mb >= 0.0 and rcpt.peak_cpus >= 1

    # assemble_vaxrank_inputs reads hmf_output_manifest.json cleanly & bridges into purity_evidence!
    assembled = assemble_vaxrank_inputs(ok_out, sample="COLO829")
    assert assembled.tumor_purity == pytest.approx(0.74)
    assert "--purity-evidence" in assembled.recommended_vaxrank_flags


def test_purple_qc_failure_propagates_to_purity_selection(tmp_path):
    pair = resolve_hmf_specimen_pairs(
        PatientManifest(
            patient_id="PT_FAILQC",
            assays=(
                AssayInput("t1", "illumina", "wgs", "tumor", specimen_id="S_FAIL", aliquot_id="A1", bam="gs://b/t.bam"),
                AssayInput("n1", "illumina", "wgs", "normal", bam="gs://b/n.bam"),
            ),
        )
    )[0]
    out_m = HmfOutputManifest.for_pair(pair, purple_dir=tmp_path / "purple", somatic_mode="no_small_variant", has_sv_vcf=False)
    _write_synthetic_purple_outputs(out_m, purity=0.08, ploidy=2.0, qc_status="FAIL_NO_TUMOR")
    est = purple_outputs_to_purity_estimate(out_m)
    assert est.qc.status == "fail"
    assert "fail_no_tumor" in est.qc.flags
    assert est.is_usable_for_ccf is False
    recs = build_scoped_purity_evidence_records([out_m])
    sel = select_purity_for_dna_ccf(recs["S_FAIL"], target_aliquot_id="A1")
    assert sel.status == "missing"
    assert sel.selected is None


# ---------------------------------------------------------------------------
# Criterion 5: Matched mixture concordance validation + opt-in public test
# ---------------------------------------------------------------------------
_TEST_MIXTURE_DATASETS: dict[str, dict[str, object]] = {
    "colo829_dilution_series": {
        "reference_points": (
            MixtureReferencePoint("COLO829_MIX_20", expected_purity=0.20, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_40", expected_purity=0.40, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_60", expected_purity=0.60, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_80", expected_purity=0.80, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_100", expected_purity=1.00, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
        ),
    },
    "seqc2_hcc1395_dilution_series": {
        "reference_points": (
            MixtureReferencePoint("HCC1395_MIX_20", expected_purity=0.20, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_50", expected_purity=0.50, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_75", expected_purity=0.75, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_100", expected_purity=1.00, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
        ),
    },
}


def test_mixture_concordance_validation_with_receipts_and_failure_gates(tmp_path):
    ds = _TEST_MIXTURE_DATASETS["colo829_dilution_series"]
    refs: tuple[MixtureReferencePoint, ...] = ds["reference_points"]  # type: ignore[assignment]
    observed_offsets = (0.01, -0.02, 0.015, -0.01, -0.02)

    receipts: list[HmfRunReceipt] = []
    for ref, delta in zip(refs, observed_offsets, strict=True):
        m = PatientManifest(
            patient_id="COLO829_MIX",
            assays=(
                AssayInput(
                    assay_id=f"t_{ref.specimen_id}",
                    platform="illumina",
                    assay_type="wgs",
                    role="tumor",
                    specimen_id=ref.specimen_id,
                    aliquot_id=ref.specimen_id,
                    bam=f"gs://b/{ref.specimen_id}.cram",
                ),
                AssayInput("n_colo829bl", "illumina", "wgs", "normal", bam="gs://b/COLO829BL.cram"),
            ),
        )
        pair = resolve_hmf_specimen_pairs(m)[0]
        out_m = HmfOutputManifest.for_pair(
            pair,
            purple_dir=tmp_path / ref.specimen_id / "purple",
            somatic_mode="with_somatic_vcf",
        )
        _write_synthetic_purple_outputs(
            out_m,
            purity=round(ref.expected_purity + delta, 4),
            ploidy=3.08,
        )
        receipts.append(
            HmfRunReceipt(
                pair_id=pair.pair_id,
                specimen_id=ref.specimen_id,
                aliquot_id=ref.specimen_id,
                tumor_sample=pair.tumor_sample_name,
                normal_sample=pair.normal_sample_name,
                genome_build="GRCh38",
                somatic_mode="with_somatic_vcf",
                stage_timings_s={"amber": 420.0, "cobalt": 380.0, "purple": 210.0},
                total_wall_time_s=630.0,
                peak_rss_mb=18432.0,
                peak_cpus=16,
                outputs=out_m,
            )
        )

    report = validate_hmf_mixture_concordance(
        refs,
        receipts,
        dataset_name="colo829_dilution_series",
        purity_tolerance=0.05,
    )
    assert report.schema == HMF_MIXTURE_VALIDATION_SCHEMA
    assert report.passed is True
    assert report.mae_purity is not None and report.mae_purity < 0.02
    assert report.max_abs_error_purity is not None and report.max_abs_error_purity <= 0.02
    assert report.pearson_r is not None and report.pearson_r > 0.995
    assert report.total_wall_time_s == pytest.approx(630.0 * len(refs))
    assert report.max_peak_rss_mb == pytest.approx(18432.0)
    assert json.loads(report.to_json())["passed"] is True

    # Missing a specimen receipt fails concordance cleanly
    incomplete = validate_hmf_mixture_concordance(refs, receipts[:-1], dataset_name="colo829_dilution_series")
    assert incomplete.passed is False
    assert any("Missing HMF run receipt" in n for n in incomplete.notes)

    # Hardcoding purity 1.0 across a 20%-100% dilution series fails concordance cleanly!
    bad_dir = tmp_path / "hardcoded_1_0"
    bad_receipts: list[HmfRunReceipt] = []
    for rcpt in receipts:
        pdir = bad_dir / rcpt.specimen_id
        out_m = HmfOutputManifest.from_dict(
            {
                **rcpt.outputs.to_dict(),
                "output_dir": str(pdir),
                "files": {
                    k: (str(pdir / Path(v).name) if v else None)
                    for k, v in rcpt.outputs.to_dict()["files"].items()
                },
            }
        )
        _write_synthetic_purple_outputs(out_m, purity=1.0, ploidy=3.1)
        bad_receipts.append(HmfRunReceipt.from_dict({**rcpt.to_dict(), "outputs": out_m.to_dict()}))
    hardcoded_rep = validate_hmf_mixture_concordance(refs, bad_receipts, dataset_name="colo829_hardcoded_check")
    assert hardcoded_rep.passed is False
    assert hardcoded_rep.max_abs_error_purity == pytest.approx(0.8)


def test_opt_in_public_matched_mixture_validation():
    """Opt-in public matched validation harness (set MAGNETAR_HMF_PUBLIC_VALIDATION=<dir-of-receipts>)."""
    receipts_dir_raw = os.environ.get("MAGNETAR_HMF_PUBLIC_VALIDATION")
    if not receipts_dir_raw:
        pytest.skip(
            "Set MAGNETAR_HMF_PUBLIC_VALIDATION to a directory of real COLO829/HCC1395 HmfRunReceipt JSONs "
            "for opt-in public matched mixture validation."
        )
    dataset_key = os.environ.get("MAGNETAR_HMF_VALIDATION_DATASET", "colo829_dilution_series")
    dataset = _TEST_MIXTURE_DATASETS[dataset_key]
    receipt_files = sorted(Path(receipts_dir_raw).rglob("*hmf_run_receipt*.json"))
    assert receipt_files, f"No HMF run receipts found under {receipts_dir_raw}"
    receipts = [HmfRunReceipt.from_json(p.read_text(encoding="utf-8")) for p in receipt_files]
    report = validate_hmf_mixture_concordance(
        dataset["reference_points"],  # type: ignore[arg-type]
        receipts,
        dataset_name=dataset_key,
    )
    assert report.passed is True, f"Public matched validation failed: {report.to_json()}"
