"""Comprehensive tests for the optional multi-sample PyClone-VI adapter (openvax/magnetar#40)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.assemble import discover_outputs
from magnetar.execution import ACCESS_BY_TOOL
from magnetar.preflight import AlignmentHeaderSummary
from magnetar.purity import (
    PurityEstimate,
    PurityEvidenceRecord,
    PurityMethod,
    PurityQC,
    PurityUncertainty,
    SpecimenIdentity,
)
from magnetar.pyclone import (
    PYCLONE_VI_IMAGE,
    PYCLONE_VI_INPUT_COLUMNS,
    PYCLONE_VI_RESULT_COLUMNS,
    PYCLONE_VI_VERSION,
    CopyNumberInterval,
    PatientPyCloneJob,
    PyCloneVICommandPlan,
    PyCloneVIFitConfig,
    PyCloneVIResultRow,
    PyCloneVIResults,
    RecountRecord,
    SpecimenCopyNumberInput,
    bounded_native_thread_env,
    build_patient_snv_union,
    build_pyclone_vi_commands,
    build_pyclone_vi_matrix,
    build_pyclone_vi_stage_spec,
    build_pyclone_vi_workflow,
    export_pyclone_vi_for_vaxrank,
    load_cn_segments_tsv,
    normal_cn_for_contig,
    normalize_nuclear_snv,
    parse_mpileup_bases,
    parse_pyclone_vi_results,
    partition_loci_into_intervals,
    recount_loci_parallel,
    recount_loci_serial,
    run_patients_concurrently,
    run_pyclone_vi_fit,
    separate_biological_samples,
    validate_pyclone_vi_matrix,
    verify_vaxrank_pyclone_vi_tsv,
)
from magnetar.registry import TOOL_TARGETS, TOOLS
from magnetar.workflow import BackendRuntimeConfig

VAXRANK_CLONALITY_REF_PATH = Path("/Users/iskander/code/vaxrank-perf-wt/vaxrank/clonality.py")


def _load_vaxrank_clonality_module():
    """Load installed ``vaxrank.clonality`` or the local read-only Vaxrank reference module."""
    try:
        import vaxrank.clonality as mod  # type: ignore[import-not-found]

        return mod
    except ImportError:
        pass
    if VAXRANK_CLONALITY_REF_PATH.is_file():
        mod_name = "vaxrank_clonality_ref"
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, VAXRANK_CLONALITY_REF_PATH)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod
    return None


def _synthetic_pyclone_vi_executor(
    plan: PyCloneVICommandPlan,
    input_tsv: Path,
    fit_h5: Path,
    results_tsv: Path,
) -> None:
    """Deterministic seeded test executor simulating external PyClone-VI joint clustering.

    Reads the validated PyClone-VI input TSV, estimates per-mutation per-sample CCF,
    runs deterministic seeded 2-means / k-means clustering across sample CCF vectors,
    writes a placeholder ``.h5`` artifact, and writes a standard PyClone-VI results TSV.
    """
    assert plan.env["OMP_NUM_THREADS"] == str(plan.threads_per_fit)
    assert plan.env["OPENBLAS_NUM_THREADS"] == str(plan.threads_per_fit)
    assert plan.env["NUMBA_NUM_THREADS"] == str(plan.threads_per_fit)
    assert plan.env["PYTHONHASHSEED"] == str(plan.seed)

    rows_by_mut: dict[str, dict[str, dict[str, float]]] = {}
    samples_ordered: list[str] = []
    with open(input_tsv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            mid = row["mutation_id"]
            sid = row["sample_id"]
            if sid not in samples_ordered:
                samples_ordered.append(sid)
            ref_c = int(row["ref_counts"])
            alt_c = int(row["alt_counts"])
            maj_cn = int(row["major_cn"])
            min_cn = int(row["minor_cn"])
            norm_cn = int(row["normal_cn"])
            purity = float(row["tumour_content"])
            depth = ref_c + alt_c
            vaf = alt_c / depth
            denom = purity * (maj_cn + min_cn) + (1.0 - purity) * norm_cn
            ccf = max(0.0, min(1.0, (vaf * denom) / purity))
            # Binomial standard error propagated to CCF
            se_vaf = math.sqrt(max(vaf * (1.0 - vaf), 1e-4) / max(depth, 1))
            se_ccf = min(0.35, round(se_vaf * denom / purity, 6))
            rows_by_mut.setdefault(mid, {})[sid] = {"ccf": ccf, "se": se_ccf}

    mut_ids = sorted(rows_by_mut)
    vectors = {mid: [rows_by_mut[mid][s]["ccf"] for s in samples_ordered] for mid in mut_ids}

    # Deterministic seeded clustering into up to 2 clones (truncal vs subclonal) when separation exists
    rng = random.Random(plan.seed)
    spread_vals = [max(v) - min(v) for v in vectors.values()]
    mean_vals = [sum(v) / len(v) for v in vectors.values()]
    has_two_clones = len(mut_ids) >= 2 and (max(mean_vals) - min(mean_vals) >= 0.20 or max(spread_vals) >= 0.25)

    assignments: dict[str, int] = {}
    if not has_two_clones:
        for mid in mut_ids:
            assignments[mid] = 0
        centers = [[sum(vectors[m][i] for m in mut_ids) / len(mut_ids) for i in range(len(samples_ordered))]]
    else:
        # Initialize with highest-mean and lowest-earliest mutations (deterministic given seed)
        jitter = rng.random() * 1e-9
        hi_mid = max(mut_ids, key=lambda m: (sum(vectors[m]) / len(vectors[m]) + jitter, m))
        lo_mid = min(mut_ids, key=lambda m: (vectors[m][0] + jitter, m))
        centers = [list(vectors[hi_mid]), list(vectors[lo_mid])]
        for _ in range(15):
            for mid in mut_ids:
                d0 = sum((a - b) ** 2 for a, b in zip(vectors[mid], centers[0], strict=True))
                d1 = sum((a - b) ** 2 for a, b in zip(vectors[mid], centers[1], strict=True))
                assignments[mid] = 0 if d0 <= d1 else 1
            for cid in (0, 1):
                members = [m for m in mut_ids if assignments[m] == cid]
                if members:
                    centers[cid] = [
                        sum(vectors[m][i] for m in members) / len(members) for i in range(len(samples_ordered))
                    ]

    fit_h5.write_bytes(b"MOCK_PYCLONE_VI_H5\n")
    with open(results_tsv, "w", encoding="utf-8", newline="") as out_fh:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(PYCLONE_VI_RESULT_COLUMNS)
        for mid in mut_ids:
            cid = assignments[mid]
            for idx, sid in enumerate(samples_ordered):
                c_prev = max(0.0, min(1.0, centers[cid][idx]))
                c_std = rows_by_mut[mid][sid]["se"]
                if len(centers) == 2:
                    d0 = math.sqrt(sum((a - b) ** 2 for a, b in zip(vectors[mid], centers[0], strict=True)))
                    d1 = math.sqrt(sum((a - b) ** 2 for a, b in zip(vectors[mid], centers[1], strict=True)))
                    prob = 1.0 / (1.0 + math.exp(-8.0 * (abs(d0 - d1))))
                else:
                    prob = 0.99
                writer.writerow([mid, sid, str(cid), f"{c_prev:.6f}", f"{c_std:.6f}", f"{prob:.6f}"])


def _make_purity_record(
    specimen_id: str,
    aliquot_id: str,
    estimates: list[tuple[str, str, str, float, tuple[float, float] | None]],
) -> PurityEvidenceRecord:
    """Helper to build a ``PurityEvidenceRecord`` for tests."""
    items: list[PurityEstimate] = []
    for eid, assay, method_name, pt, ci in estimates:
        is_dna = assay.startswith("dna")
        unc = (
            PurityUncertainty(
                status="interval",
                lower=ci[0],
                upper=ci[1],
                interval_type="model_range",
                is_calibrated_ci=False,
            )
            if ci is not None
            else PurityUncertainty(status="point_only_unquantified")
        )
        items.append(
            PurityEstimate(
                estimate_id=eid,
                specimen=SpecimenIdentity(specimen_id=specimen_id, aliquot_id=aliquot_id),
                assay=assay,
                quantity="dna_tumor_cell_fraction" if is_dna else "rna_tumor_content_estimate",
                units="fraction_of_cells" if is_dna else "fraction_of_rna_reference_calibrated",
                point_estimate=pt,
                uncertainty=unc,
                method=PurityMethod(name=method_name),
                qc=PurityQC(status="pass"),
            )
        )
    return PurityEvidenceRecord(specimen_id=specimen_id, estimates=tuple(items))


def _make_dummy_bam_and_index(directory: Path, name: str) -> tuple[Path, Path, str]:
    bam = directory / f"{name}.bam"
    bai = directory / f"{name}.bam.bai"
    bam.write_bytes(b"BAM_DUMMY_" + name.encode("utf-8"))
    idx_bytes = b"BAI_INDEX_" + name.encode("utf-8")
    bai.write_bytes(idx_bytes)
    return bam, bai, hashlib.sha256(idx_bytes).hexdigest()


# ---------------------------------------------------------------------------
# 1. Registry, Pinned Release, Thread Bounding & runplz Stage Integration
# ---------------------------------------------------------------------------


def test_registry_pin_commands_bounded_threads_and_runplz_stage() -> None:
    assert "pyclone_vi" in TOOLS
    assert "pyclone_vi" in TOOL_TARGETS
    assert "pyclone_vi" in ACCESS_BY_TOOL
    assert TOOL_TARGETS["pyclone_vi"].target_version == PYCLONE_VI_VERSION == "0.1.6"
    assert TOOL_TARGETS["pyclone_vi"].container_image == PYCLONE_VI_IMAGE
    assert "pyclone-vi:0.1.6" in PYCLONE_VI_IMAGE

    cfg = PyCloneVIFitConfig(num_clusters=20, density="beta-binomial", num_restarts=15, seed=1337, threads_per_fit=2)
    plan = build_pyclone_vi_commands("in.tsv", "fit.h5", "out.tsv", config=cfg)
    assert plan.fit_argv[:2] == ("pyclone-vi", "fit")
    assert "--seed" in plan.fit_argv and "1337" in plan.fit_argv
    assert "--density" in plan.fit_argv and "beta-binomial" in plan.fit_argv
    assert "--num-restarts" in plan.fit_argv and "15" in plan.fit_argv
    assert plan.write_results_argv[:2] == ("pyclone-vi", "write-results-file")
    assert plan.env["OMP_NUM_THREADS"] == "2"
    assert plan.env["OPENBLAS_NUM_THREADS"] == "2"
    assert plan.env["NUMBA_NUM_THREADS"] == "2"
    assert plan.env["OMP_MAX_ACTIVE_LEVELS"] == "1"
    assert plan.env["PYTHONHASHSEED"] == "1337"

    # Never raise an existing lower site thread limit
    capped = bounded_native_thread_env(4, seed=7, parent_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "16"})
    assert capped["OMP_NUM_THREADS"] == "1"
    assert capped["OPENBLAS_NUM_THREADS"] == "4"
    assert capped["NUMBA_NUM_THREADS"] == "4"

    # Reuses existing Magnetar StageSpec / WorkflowSpec / runplz compiler
    stage = build_pyclone_vi_stage_spec(stage_id="pyclone_fit", config=cfg)
    assert stage.tool == "pyclone_vi"
    assert stage.target_version == PYCLONE_VI_VERSION
    assert stage.resources.min_cpu == 2
    assert stage.params["ancestry_inferred"] == "false"

    wf = build_pyclone_vi_workflow(
        "PT01",
        "pyclone_vi/PT01.input.tsv",
        runtime=BackendRuntimeConfig(backend="local"),
        config=cfg,
    )
    script = wf.render_runplz()
    assert "pyclone-vi fit" in script
    assert "pyclone-vi write-results-file" in script
    assert "--seed 1337" in script
    assert "NUMBA_NUM_THREADS=2" in script


# ---------------------------------------------------------------------------
# 2. Nuclear SNV Normalization, Exclusion Ledger & VCF Build Checking
# ---------------------------------------------------------------------------


def test_nuclear_snv_union_normalization_and_exclusions(tmp_path: Path) -> None:
    vcf_t0 = tmp_path / "t0.vcf"
    vcf_t1 = tmp_path / "t1.vcf"
    vcf_t0.write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38.d1.vd1.fa\n"
        "##contig=<ID=chr7,length=159345973>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        # Padded SNV normalizes to 7:140753336:A:T
        "chr7\t140753335\t.\tGA\tGT\t.\tPASS\t.\n"
        # Mitochondrial SNV -> excluded (non_nuclear_contig)
        "chrM\t16519\t.\tT\tC\t.\tPASS\t.\n"
        # Alt/decoy contig -> excluded (non_nuclear_contig)
        "chr1_KI270706v1_random\t500\t.\tA\tG\t.\tPASS\t.\n"
        # Indel -> excluded (non_snv)
        "chr17\t7577120\t.\tCTG\tC\t.\tPASS\t.\n"
        # MNV -> excluded (non_snv)
        "chr12\t25245350\t.\tCA\tGT\t.\tPASS\t.\n"
        # Symbolic SV -> excluded (non_snv)
        "chr3\t178936091\t.\tG\t<DEL>\t.\tPASS\t.\n",
        encoding="utf-8",
    )
    vcf_t1.write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38.d1.vd1.fa\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        # Same BRAF SNV without chr prefix -> deduplicated into union!
        "7\t140753336\t.\tA\tT\t.\tPASS\t.\n"
        # Rising subclone SNV on chr17
        "chr17\t7577538\t.\tC\tT\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    union = build_patient_snv_union(
        "PT01",
        genome_build="GRCh38",
        sample_vcfs={"T0": vcf_t0, "T1": vcf_t1},
    )
    assert [loc.mutation_id for loc in union.loci] == ["7:140753336:A:T", "17:7577538:C:T"]
    assert union.loci[0].source_samples == ("T0", "T1")
    assert union.loci[1].source_samples == ("T1",)

    reasons = {ex.mutation_id: ex.reason for ex in union.excluded}
    assert reasons["M:16519:T:C"] == "non_nuclear_contig"
    assert reasons["1_KI270706V1_RANDOM:500:A:G"] == "non_nuclear_contig"
    assert reasons["17:7577120:CTG:C"] == "non_snv"
    assert reasons["12:25245350:CA:GT"] == "non_snv"
    assert reasons["3:178936091:G:<DEL>"] == "non_snv"

    # Sex-aware normal_cn
    assert normal_cn_for_contig("chr7", sex="female") == 2
    assert normal_cn_for_contig("chrX", sex="male") == 1
    assert normal_cn_for_contig("chrY", sex="male") == 1
    assert normal_cn_for_contig("chrX", sex="female") == 2
    assert normal_cn_for_contig("chrY", sex="female") == 0

    # Conflicting VCF reference build fails fast
    bad_vcf = tmp_path / "grch37.vcf"
    bad_vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=1,length=249250621>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t100\t.\tA\tG\t.\tPASS\t.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Genome build mismatch"):
        build_patient_snv_union("PT01", genome_build="GRCh38", sample_vcfs={"T0": bad_vcf})

    # Invalid identical ref==alt SNV
    snv_none, excl_same = normalize_nuclear_snv("chr1", 100, "A", "A")
    assert snv_none is None and excl_same is not None and excl_same.reason == "invalid_coordinates"


# ---------------------------------------------------------------------------
# 3. Identity, Build, Contamination, Conflicting Purity & Technical Reruns
# ---------------------------------------------------------------------------


def test_specimen_validation_conflicting_purity_contamination_identity_and_reruns(tmp_path: Path) -> None:
    bam1, bai1, _ = _make_dummy_bam_and_index(tmp_path, "t0_run1")
    bam2, bai2, _ = _make_dummy_bam_and_index(tmp_path, "t0_run2")
    bam3, bai3, _ = _make_dummy_bam_and_index(tmp_path, "t1")

    # (a) Duplicate technical processing of the same biological aliquot/library is separated cleanly
    t0_run1 = SpecimenCopyNumberInput(
        sample_id="T0_primary",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam1),
        index_uri=str(bai1),
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_1",
        library_id="LIB_A",
        processing_run_id="run_bwa_v1",
        purity=0.75,
        mean_coverage=60.0,
        identity_fingerprint="FP_PT01",
        germline_concordance=0.99,
        contamination_fraction=0.01,
    )
    t0_run2_dup = SpecimenCopyNumberInput(
        sample_id="T0_primary_recalled",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam2),
        index_uri=str(bai2),
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_1",
        library_id="LIB_A",
        processing_run_id="run_minibwa_v2",
        is_technical_rerun=True,
        purity=0.76,
        mean_coverage=62.0,
        identity_fingerprint="FP_PT01",
        germline_concordance=0.99,
        contamination_fraction=0.01,
    )
    t1_bio = SpecimenCopyNumberInput(
        sample_id="T1_relapse",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam3),
        index_uri=str(bai3),
        specimen_id="SPEC_T1",
        aliquot_id="ALIQ_2",
        library_id="LIB_B",
        timepoint_index=1,
        timepoint_label="T1",
        purity=0.65,
        mean_coverage=70.0,
        identity_fingerprint="FP_PT01",
        germline_concordance=0.98,
        contamination_fraction=0.015,
    )

    sel = separate_biological_samples([t0_run1, t0_run2_dup, t1_bio])
    assert sel.ok
    assert [s.sample_id for s in sel.biological_samples] == ["T0_primary", "T1_relapse"]
    assert len(sel.technical_reruns) == 1
    assert sel.technical_reruns[0].selected_run_id == "run_bwa_v1"
    assert sel.technical_reruns[0].excluded_run_ids == ("run_minibwa_v2",)

    # Reject policy refuses duplicate technical reruns outright
    sel_reject = separate_biological_samples([t0_run1, t0_run2_dup, t1_bio], rerun_policy="reject")
    assert not sel_reject.ok
    assert any(err.code == "duplicate_technical_rerun" for err in sel_reject.errors)

    # (b) Conflicting purity across technical reruns of the same aliquot -> error!
    t0_conflicting_rerun = SpecimenCopyNumberInput(
        sample_id="T0_primary_recalled",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam2),
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_1",
        library_id="LIB_A",
        processing_run_id="run_alt",
        is_technical_rerun=True,
        purity=0.40,  # disagrees with 0.75 by 0.35!
    )
    sel_conflict_rerun = separate_biological_samples([t0_run1, t0_conflicting_rerun])
    assert not sel_conflict_rerun.ok
    assert any(err.code == "conflicting_purity" for err in sel_conflict_rerun.errors)

    # (c) Conflicting DNA purity estimates inside PurityEvidenceRecord -> error!
    conflict_rec = _make_purity_record(
        "SPEC_T0",
        "ALIQ_1",
        [
            ("purple_1", "dna_wgs", "purple", 0.80, (0.75, 0.85)),
            ("facets_1", "dna_wgs", "facets", 0.45, (0.40, 0.50)),
        ],
    )
    spec_conflict_ev = SpecimenCopyNumberInput(
        sample_id="T0_conflict",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam1),
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_1",
        purity_evidence=conflict_rec,
    )
    sel_ev = separate_biological_samples([spec_conflict_ev])
    assert not sel_ev.ok
    assert any(err.code == "conflicting_purity" for err in sel_ev.errors)

    # (d) RNA-only purity evidence rejected for DNA PyClone-VI
    rna_only_rec = _make_purity_record(
        "SPEC_T0",
        "ALIQ_1",
        [("trufflepig_1", "rna_bulk", "trufflepig", 0.65, (0.55, 0.75))],
    )
    spec_rna_only = SpecimenCopyNumberInput(
        sample_id="T0_rna_only",
        patient_id="PT01",
        genome_build="GRCh38",
        alignment_uri=str(bam1),
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_1",
        purity_evidence=rna_only_rec,
    )
    sel_rna = separate_biological_samples([spec_rna_only])
    assert not sel_rna.ok
    assert any(err.code == "missing_dna_purity" for err in sel_rna.errors)

    # (e) Build mismatch (declared + header), contamination, and identity swap all caught!
    bad_spec = SpecimenCopyNumberInput(
        sample_id="T_bad",
        patient_id="PT_WRONG",
        genome_build="GRCh37",
        alignment_uri=str(bam3),
        purity=0.70,
        contamination_fraction=0.12,
        germline_concordance=0.45,
        identity_fingerprint="FP_OTHER_PATIENT",
        alignment_header=AlignmentHeaderSummary(contigs={"1": 249250621, "2": 243199373, "17": 81195210}),
    )
    sel_bad = separate_biological_samples(
        [t0_run1, bad_spec],
        expected_patient_id="PT01",
        expected_genome_build="GRCh38",
    )
    error_codes = {e.code for e in sel_bad.errors}
    assert {
        "patient_id_mismatch",
        "genome_build_mismatch",
        "header_build_mismatch",
        "contamination_exceeded",
        "identity_swap_detected",
    } <= error_codes


# ---------------------------------------------------------------------------
# 4. Mpileup Parser, Parallel vs Serial Recount & Shared Verified Indexes
# ---------------------------------------------------------------------------


def test_parse_mpileup_bases_and_parallel_serial_recount_equivalence(tmp_path: Path) -> None:
    # Complex mpileup pileup string: read starts (^~.), read ends (.$), multi-digit indels (+12..., -2..), alt calls
    pileup = "^~..,.$,+12ACGTACGTACGT.-2ATttT*N^!a"
    ref_c, alt_map, other_c = parse_mpileup_bases("A", pileup)
    # 6 ref matches (., ., ,, ., ,, .) + 1 'a' matching ref A = 7 ref; 3 'T'/'t' alt; 2 other (*, N)
    assert ref_c == 7
    assert alt_map["T"] == 3
    assert alt_map["C"] == 0
    assert alt_map["G"] == 0
    assert other_c == 2

    bam_a, bai_a, sha_a = _make_dummy_bam_and_index(tmp_path, "sample_A")
    bam_b, bai_b, sha_b = _make_dummy_bam_and_index(tmp_path, "sample_B")
    spec_a = SpecimenCopyNumberInput(
        sample_id="S_A",
        patient_id="PT_PAR",
        genome_build="GRCh38",
        alignment_uri=str(bam_a),
        index_uri=str(bai_a),
        index_sha256=sha_a,
        purity=0.80,
    )
    spec_b = SpecimenCopyNumberInput(
        sample_id="S_B",
        patient_id="PT_PAR",
        genome_build="GRCh38",
        alignment_uri=str(bam_b),
        index_uri=str(bai_b),
        index_sha256=sha_b,
        purity=0.60,
    )

    # Create 24 loci spread across multiple contigs and intervals
    raw_variants = [
        (f"chr{(i % 4) + 1}", 1_000_000 + i * 2_000_000, "A", "G")
        for i in range(24)
    ]
    union = build_patient_snv_union("PT_PAR", sample_variants={"S_A": raw_variants})
    shards = partition_loci_into_intervals(union.loci, interval_size_bp=5_000_000, max_loci_per_interval=4)
    assert len(shards) > 4

    def deterministic_recounter(spec, vidx, shard):
        assert vidx.verified is True
        assert vidx.index_sha256 in (sha_a, sha_b)
        out = []
        for loc in shard.loci:
            alt = 35 if spec.sample_id == "S_A" else 18
            ref = 65 if spec.sample_id == "S_A" else 82
            out.append(
                RecountRecord(
                    mutation_id=loc.mutation_id,
                    sample_id=spec.sample_id,
                    contig=loc.contig,
                    pos=loc.pos,
                    ref=loc.ref,
                    alt=loc.alt,
                    ref_counts=ref,
                    alt_counts=alt,
                    callable=True,
                    interval_id=shard.interval_id,
                )
            )
        return out

    serial = recount_loci_serial(
        [spec_a, spec_b],
        union.loci,
        deterministic_recounter,
        interval_size_bp=5_000_000,
        max_loci_per_interval=4,
        require_local_indexes=True,
    )
    parallel = recount_loci_parallel(
        [spec_a, spec_b],
        union.loci,
        deterministic_recounter,
        max_workers=4,
        interval_size_bp=5_000_000,
        max_loci_per_interval=4,
        require_local_indexes=True,
    )

    # Exact equivalence between multi-worker parallel recount and single-worker fixture!
    assert parallel.records == serial.records
    assert len(parallel.records) == 2 * len(union.loci)
    # Verified index was checked ONCE per specimen and shared across all interval shards!
    assert parallel.index_verification_calls == 2
    assert parallel.task_count == 2 * len(shards)
    assert parallel.task_count > parallel.index_verification_calls

    # Corrupt index checksum is rejected immediately
    bad_idx_spec = SpecimenCopyNumberInput(
        sample_id="S_BAD",
        patient_id="PT_PAR",
        genome_build="GRCh38",
        alignment_uri=str(bam_a),
        index_uri=str(bai_a),
        index_sha256="0" * 64,
        purity=0.80,
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        recount_loci_serial([bad_idx_spec], union.loci[:2], deterministic_recounter, require_local_indexes=True)


# ---------------------------------------------------------------------------
# 5. End-to-End Acceptance Fixture (#40): Two Clones, Stable Shared Event,
#    Rising Subclone, Uncallable Region, Ambiguous CN, Duplicate Processing,
#    Sensitivity, Reproducibility, Memory/Throughput & Vaxrank Verification
# ---------------------------------------------------------------------------


def test_end_to_end_two_clones_uncallable_region_duplicate_processing_and_vaxrank(tmp_path: Path) -> None:
    bam_t0, bai_t0, sha_t0 = _make_dummy_bam_and_index(tmp_path, "PT40_T0_run1")
    bam_t0_dup, bai_t0_dup, sha_t0_dup = _make_dummy_bam_and_index(tmp_path, "PT40_T0_run2")
    bam_t1, bai_t1, sha_t1 = _make_dummy_bam_and_index(tmp_path, "PT40_T1")

    # Load CN segments from a Sequenza-style TSV to verify CN segment parser too
    cn_t0_tsv = tmp_path / "t0_segments.txt"
    cn_t0_tsv.write_text(
        "chromosome\tstart.pos\tend.pos\tCNt\tA\tB\n"
        "chr1\t1\t5000000\t2\t1\t1\n"
        "chr2\t1\t5000000\t2\t2\t0\n"
        "chr7\t1\t200000000\t3\t2\t1\n"
        "chr17\t1\t20000000\t2\t1\t1\n"
        "chr5\t1\t5000000\t0\t0\t0\n"
        "chr9\t1000\t5000\t2\t1\t1\n"
        "chr9\t2000\t6000\t3\t2\t1\n",
        encoding="utf-8",
    )
    segs_t0 = load_cn_segments_tsv(cn_t0_tsv, source_tool="sequenza")
    segs_t1 = (
        CopyNumberInterval("1", 1, 5_000_000, major_cn=1, minor_cn=1),
        CopyNumberInterval("2", 1, 5_000_000, major_cn=2, minor_cn=0),
        CopyNumberInterval("7", 1, 200_000_000, major_cn=2, minor_cn=1),
        CopyNumberInterval("17", 1, 20_000_000, major_cn=1, minor_cn=1),
        CopyNumberInterval("5", 1, 5_000_000, major_cn=0, minor_cn=0),
        CopyNumberInterval("9", 1000, 6000, major_cn=1, minor_cn=1),
    )

    purity_ev_t0 = _make_purity_record("SPEC_T0", "ALIQ_T0", [("purple_t0", "dna_wgs", "purple", 0.80, (0.74, 0.86))])
    purity_ev_t1 = _make_purity_record("SPEC_T1", "ALIQ_T1", [("purple_t1", "dna_wgs", "purple", 0.70, (0.64, 0.76))])

    spec_t0 = SpecimenCopyNumberInput(
        sample_id="T0_primary",
        patient_id="PT40",
        genome_build="GRCh38",
        alignment_uri=str(bam_t0),
        index_uri=str(bai_t0),
        index_sha256=sha_t0,
        sex="female",
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_T0",
        library_id="LIB_T0",
        processing_run_id="run1_primary",
        timepoint_index=0,
        timepoint_label="T0",
        region_label="primary",
        purity_evidence=purity_ev_t0,
        cn_segments=segs_t0,
        contamination_fraction=0.008,
        identity_fingerprint="PT40_GERMLINE_FP",
        germline_concordance=0.995,
        mean_coverage=80.0,
    )
    # Duplicate technical rerun of T0_primary (same specimen/aliquot/library)
    spec_t0_dup = SpecimenCopyNumberInput(
        sample_id="T0_primary_realign_dup",
        patient_id="PT40",
        genome_build="GRCh38",
        alignment_uri=str(bam_t0_dup),
        index_uri=str(bai_t0_dup),
        index_sha256=sha_t0_dup,
        sex="female",
        specimen_id="SPEC_T0",
        aliquot_id="ALIQ_T0",
        library_id="LIB_T0",
        processing_run_id="run2_rerun",
        is_technical_rerun=True,
        timepoint_index=0,
        timepoint_label="T0",
        region_label="primary",
        purity=0.80,
        cn_segments=segs_t0,
        contamination_fraction=0.008,
        identity_fingerprint="PT40_GERMLINE_FP",
        germline_concordance=0.995,
        mean_coverage=82.0,
    )
    spec_t1 = SpecimenCopyNumberInput(
        sample_id="T1_relapse",
        patient_id="PT40",
        genome_build="GRCh38",
        alignment_uri=str(bam_t1),
        index_uri=str(bai_t1),
        index_sha256=sha_t1,
        sex="female",
        specimen_id="SPEC_T1",
        aliquot_id="ALIQ_T1",
        library_id="LIB_T1",
        processing_run_id="run1_t1",
        timepoint_index=1,
        timepoint_label="T1",
        region_label="relapse",
        purity_evidence=purity_ev_t1,
        cn_segments=segs_t1,
        contamination_fraction=0.012,
        identity_fingerprint="PT40_GERMLINE_FP",
        germline_concordance=0.992,
        mean_coverage=85.0,
    )

    selection = separate_biological_samples([spec_t0, spec_t0_dup, spec_t1])
    assert selection.ok
    assert [s.sample_id for s in selection.biological_samples] == ["T0_primary", "T1_relapse"]
    assert len(selection.technical_reruns) == 1

    # Patient mutation union:
    # - 3 stable shared truncal SNVs (Clone 0: CCF ~ 0.98 in T0 and T1)
    # - 3 rising subclone SNVs (Clone 1: CCF ~ 0.15 in T0 -> CCF ~ 0.78 in T1)
    # - 1 uncallable-region SNV (callable in T0, uncallable in T1 -> MUST be excluded, NOT zero-filled!)
    # - 1 uncalled-VCF-only SNV (no real alignment recount in T1 -> excluded as missing_coverage_uncalled!)
    # - 1 homozygous-deletion SNV on chr5 (major_cn=0 -> excluded as zero_major_cn!)
    # - 1 ambiguous-CN-segment SNV on chr9 (overlapping conflicting segments -> ambiguous_cn_segment!)
    # - 1 mitochondrial SNV & 1 indel -> excluded during union!
    union = build_patient_snv_union(
        "PT40",
        genome_build="GRCh38",
        sample_variants={
            "T0_primary": [
                ("chr1", 1_000_100, "A", "G"),  # Truncal 1 (diploid)
                ("chr2", 2_000_200, "C", "T"),  # Truncal 2 (CN-LOH 2+0)
                ("chr7", 140_753_336, "A", "T"),  # Truncal 3 (gain 2+1)
                ("chr17", 7_577_120, "C", "T"),  # Rising subclone 1 (called at low VAF in T0)
                ("chr1", 3_000_000, "G", "A"),  # Uncallable in T1!
                ("chr1", 4_000_000, "T", "C"),  # Uncalled VCF only in T1!
                ("chr5", 1_500_000, "A", "C"),  # Zero major_cn (homdel)!
                ("chr9", 3_000, "G", "T"),  # Ambiguous CN segment in T0!
                ("chrM", 16519, "T", "C"),  # Mitochondrial -> excluded!
                ("chr1", 2_500_000, "ATG", "A"),  # Indel -> excluded!
            ],
            "T1_relapse": [
                ("chr1", 1_000_100, "A", "G"),
                ("chr2", 2_000_200, "C", "T"),
                ("chr7", 140_753_336, "A", "T"),
                ("chr17", 7_577_120, "C", "T"),  # Rising subclone 1
                ("chr17", 7_577_538, "G", "A"),  # Rising subclone 2 (only called in T1 VCF, recounted in T0!)
                ("chr1", 1_500_500, "T", "G"),  # Rising subclone 3 (only called in T1 VCF, recounted in T0!)
            ],
        },
    )

    # Expected allele counts at each locus across T0_primary (purity=0.80) and T1_relapse (purity=0.70):
    # For diploid (CN=2, normal=2): VAF = purity * CCF / 2
    #   - Truncal (CCF~1.0): T0 VAF=0.40 (alt=40, ref=60); T1 VAF=0.35 (alt=35, ref=65)
    #   - Gain 2+1 (CN=3, normal=2, denom=0.8*3+0.2*2=2.8 in T0; 0.7*3+0.3*2=2.7 in T1):
    #     1-copy truncal: T0 VAF=0.8/2.8=0.286 (alt=29, ref=71); T1 VAF=0.7/2.7=0.259 (alt=26, ref=74)
    #   - Rising subclone (CCF~0.15 in T0 -> 0.78 in T1):
    #     T0 VAF=0.8*0.15/2=0.06 (alt=6, ref=94); T1 VAF=0.7*0.78/2=0.273 (alt=27, ref=73)
    count_table: dict[tuple[str, str], tuple[int | None, int | None, bool, bool]] = {
        # (ref, alt, callable, uncalled_vcf_only)
        ("1:1000100:A:G", "T0_primary"): (60, 40, True, False),
        ("1:1000100:A:G", "T1_relapse"): (65, 35, True, False),
        ("2:2000200:C:T", "T0_primary"): (60, 40, True, False),
        ("2:2000200:C:T", "T1_relapse"): (65, 35, True, False),
        ("7:140753336:A:T", "T0_primary"): (71, 29, True, False),
        ("7:140753336:A:T", "T1_relapse"): (74, 26, True, False),
        ("17:7577120:C:T", "T0_primary"): (94, 6, True, False),
        ("17:7577120:C:T", "T1_relapse"): (73, 27, True, False),
        ("17:7577538:G:A", "T0_primary"): (94, 6, True, False),  # Recounted in T0 despite not being in T0 VCF!
        ("17:7577538:G:A", "T1_relapse"): (72, 28, True, False),
        ("1:1500500:T:G", "T0_primary"): (95, 5, True, False),
        ("1:1500500:T:G", "T1_relapse"): (73, 27, True, False),
        # Uncallable region in T1!
        ("1:3000000:G:A", "T0_primary"): (62, 38, True, False),
        ("1:3000000:G:A", "T1_relapse"): (None, None, False, False),
        # Uncalled VCF record treated improperly as VCF-only absence -> MUST be excluded!
        ("1:4000000:T:C", "T0_primary"): (60, 40, True, False),
        ("1:4000000:T:C", "T1_relapse"): (0, 0, True, True),
        # Homozygous deletion (chr5)
        ("5:1500000:A:C", "T0_primary"): (70, 30, True, False),
        ("5:1500000:A:C", "T1_relapse"): (70, 30, True, False),
        # Ambiguous CN segment (chr9)
        ("9:3000:G:T", "T0_primary"): (60, 40, True, False),
        ("9:3000:G:T", "T1_relapse"): (65, 35, True, False),
    }

    def fixture_recounter(spec, _vidx, shard):
        recs = []
        for loc in shard.loci:
            ref_c, alt_c, is_call, vcf_only = count_table[(loc.mutation_id, spec.sample_id)]
            recs.append(
                RecountRecord(
                    mutation_id=loc.mutation_id,
                    sample_id=spec.sample_id,
                    contig=loc.contig,
                    pos=loc.pos,
                    ref=loc.ref,
                    alt=loc.alt,
                    ref_counts=ref_c,
                    alt_counts=alt_c,
                    callable=is_call,
                    uncalled_vcf_only=vcf_only,
                    interval_id=shard.interval_id,
                )
            )
        return recs

    serial_batch = recount_loci_serial(selection.biological_samples, union.loci, fixture_recounter, require_local_indexes=True)
    parallel_batch = recount_loci_parallel(
        selection.biological_samples,
        union.loci,
        fixture_recounter,
        max_workers=4,
        require_local_indexes=True,
    )
    assert parallel_batch.records == serial_batch.records

    matrix = build_pyclone_vi_matrix(union, selection, parallel_batch.records, min_depth=10)
    assert matrix.is_valid
    assert validate_pyclone_vi_matrix(matrix) == ()

    # Verify exact retained set: only the 6 complete callable SNVs (3 truncal + 3 rising subclone)
    assert set(matrix.retained_mutation_ids) == {
        "1:1000100:A:G",
        "2:2000200:C:T",
        "7:140753336:A:T",
        "17:7577120:C:T",
        "17:7577538:G:A",
        "1:1500500:T:G",
    }
    assert len(matrix.rows) == 6 * 2

    # Uncallable region, uncalled-VCF-only, zero major_cn, ambiguous CN, MT, and indel are all explicitly accounted for!
    excl_by_mut = {}
    for ex in matrix.excluded_loci:
        excl_by_mut.setdefault(ex.mutation_id, set()).add(ex.reason)
    assert {"missing_coverage_uncalled", "incomplete_sample_matrix"} <= excl_by_mut["1:3000000:G:A"]
    assert {"missing_coverage_uncalled", "incomplete_sample_matrix"} <= excl_by_mut["1:4000000:T:C"]
    assert {"zero_major_cn", "incomplete_sample_matrix"} <= excl_by_mut["5:1500000:A:C"]
    assert {"ambiguous_cn_segment", "incomplete_sample_matrix"} <= excl_by_mut["9:3000:G:T"]
    assert "non_nuclear_contig" in excl_by_mut["M:16519:T:C"]
    assert "non_snv" in excl_by_mut["1:2500000:ATG:A"]

    # Never forced missing sites to zero!
    assert all(r.mutation_id != "1:3000000:G:A" for r in matrix.rows)
    assert all(r.mutation_id != "1:4000000:T:C" for r in matrix.rows)
    assert all(r.total_depth > 0 for r in matrix.rows)

    # Sensitivity report covers depth, copy number, and purity
    assert matrix.sensitivity.total_rows == 12
    assert len(matrix.sensitivity.per_specimen) == 2
    assert matrix.sensitivity.max_purity_ccf_span > 0.0
    assert matrix.sensitivity.max_cn_ccf_delta > 0.0

    # Run PyClone-VI fit twice with identical pinned seed -> exact reproducibility!
    vax_mod = _load_vaxrank_clonality_module()
    cfg = PyCloneVIFitConfig(num_clusters=10, num_restarts=5, seed=42, threads_per_fit=1)
    run1 = run_pyclone_vi_fit(
        matrix,
        tmp_path / "fit_run1",
        config=cfg,
        executor=_synthetic_pyclone_vi_executor,
        recount_seconds=parallel_batch.wall_seconds,
        recount_workers=parallel_batch.workers,
        vaxrank_clonality_module=vax_mod,
    )
    run2 = run_pyclone_vi_fit(
        matrix,
        tmp_path / "fit_run2",
        config=cfg,
        executor=_synthetic_pyclone_vi_executor,
        recount_seconds=serial_batch.wall_seconds,
        recount_workers=serial_batch.workers,
        vaxrank_clonality_module=vax_mod,
    )
    assert run1.performance.results_sha256 == run2.performance.results_sha256
    assert run1.export.results_tsv.read_text(encoding="utf-8") == run2.export.results_tsv.read_text(encoding="utf-8")

    # Verify two distinct clones: stable shared truncal event vs rising subclone!
    by_mut = run1.results.by_mutation()
    truncal_cluster = by_mut["7:140753336:A:T"][0].cluster_id
    subclone_cluster = by_mut["17:7577120:C:T"][0].cluster_id
    assert truncal_cluster != subclone_cluster
    # All truncal mutations share cluster; all rising subclone mutations share cluster
    assert by_mut["1:1000100:A:G"][0].cluster_id == truncal_cluster
    assert by_mut["2:2000200:C:T"][0].cluster_id == truncal_cluster
    assert by_mut["17:7577538:G:A"][0].cluster_id == subclone_cluster
    assert by_mut["1:1500500:T:G"][0].cluster_id == subclone_cluster

    trajectories = run1.results.cluster_prevalence_trajectories()
    # Stable shared truncal clone (~0.95-1.00 across both timepoints)
    assert trajectories[truncal_cluster]["T0_primary"] >= 0.90
    assert trajectories[truncal_cluster]["T1_relapse"] >= 0.90
    # Rising subclone (~0.15 in T0 -> ~0.78 in T1)
    assert trajectories[subclone_cluster]["T0_primary"] <= 0.25
    assert trajectories[subclone_cluster]["T1_relapse"] >= 0.65
    assert trajectories[subclone_cluster]["T1_relapse"] - trajectories[subclone_cluster]["T0_primary"] >= 0.45

    # Performance report reports memory, throughput, and reproducibility
    assert run1.performance.wall_seconds > 0.0
    assert run1.performance.throughput_loci_per_second > 0.0
    assert run1.performance.peak_memory_bytes >= 0
    assert run1.performance.seed == 42
    assert len(run1.performance.results_sha256) == 64

    # Ancestry is NOT inferred from cluster prevalence alone
    assert run1.results.ancestry_inferred is False
    assert run1.results.tree_inference_status == "not_run_optional"
    prov_doc = json.loads(run1.export.provenance_json.read_text(encoding="utf-8"))
    assert prov_doc["ancestry_inferred"] is False
    assert prov_doc["tree_inference_status"] == "not_run_optional"
    assert "cluster_prevalence_does_not_specify_phylogenetic_ancestry" in prov_doc["caveats"]
    assert prov_doc["fit_provenance"]["seed"] == 42
    assert prov_doc["fit_provenance"]["tool_version"] == PYCLONE_VI_VERSION
    assert prov_doc["callable_site_summary"]["technical_reruns_excluded_count"] == 1
    assert prov_doc["performance"]["results_sha256"] == run1.performance.results_sha256

    # Attempting to claim ancestry_inferred=True without tree inference is rejected
    with pytest.raises(ValueError, match="phylogenetic ancestry"):
        PyCloneVIResults(
            patient_id="PT40",
            genome_build="GRCh38",
            sample_ids=("T0_primary",),
            rows=(
                PyCloneVIResultRow("7:140753336:A:T", "T0_primary", "0", 0.95, 0.03, 0.99),
            ),
            fit_provenance={},
            input_provenance={},
            ancestry_inferred=True,
        )

    # Magnetar assemble discovers the results TSV (and NOT the input matrix TSV!)
    discovered = discover_outputs(tmp_path / "fit_run1")
    clonality_names = {p.name for p in discovered["clonality"]}
    assert "PT40.pyclone_vi.results.tsv" in clonality_names
    assert "PT40.pyclone_vi.input.tsv" not in clonality_names

    # Direct Vaxrank reader round-trip verification (when local Vaxrank reference or package is present)
    if vax_mod is not None:
        assert run1.export.vaxrank_verification["vaxrank_reader_verified"] is True
        loaded = vax_mod.load_pyclone_vi(run1.export.results_tsv)
        assert set(loaded.keys()) == set(matrix.retained_mutation_ids)
        assert {e.sample_id for e in loaded["7:140753336:A:T"]} == {"T0_primary", "T1_relapse"}
        # Also verify detect_and_load_clonality_file + ClonalityBundle.lookup with chr-prefixed variant
        detected = vax_mod.detect_and_load_clonality_file(run1.export.results_tsv)
        bundle = vax_mod.ClonalityBundle(records=detected)
        hit = bundle.lookup(variant=SimpleNamespace(contig="chr7", start=140753336, ref="A", alt="T"))
        assert hit is not None
        assert hit.effective_clonality is not None
        assert 0.90 <= hit.effective_clonality <= 1.0


# ---------------------------------------------------------------------------
# 6. Pre-Fit Matrix Validation Gate & Scale Verification
# ---------------------------------------------------------------------------


def test_pre_fit_validation_gate_and_vaxrank_scale_checks(tmp_path: Path) -> None:
    # Unvalidated / invalid matrix MUST NOT invoke executor!
    bad_spec = SpecimenCopyNumberInput(
        sample_id="S1",
        patient_id="PT_BAD",
        genome_build="GRCh38",
        alignment_uri="/nonexistent/s1.bam",
        purity=None,  # missing purity!
    )
    sel = separate_biological_samples([bad_spec])
    union = build_patient_snv_union("PT_BAD", sample_variants={"S1": [("chr1", 100, "A", "T")]})
    matrix = build_pyclone_vi_matrix(union, sel, [])
    assert not matrix.is_valid

    invoked = False

    def fail_if_called(*_args) -> None:
        nonlocal invoked
        invoked = True

    with pytest.raises(ValueError, match="Refusing to run PyClone-VI"):
        run_pyclone_vi_fit(matrix, tmp_path / "bad_out", executor=fail_if_called)
    assert invoked is False

    # Validate raw TSV catches zero-depth (zero-filled missing site) and incomplete sample matrices
    bad_tsv = tmp_path / "zero_filled.tsv"
    bad_tsv.write_text(
        "\t".join(PYCLONE_VI_INPUT_COLUMNS)
        + "\n"
        + "1:100:A:T\tS1\t0\t0\t1\t1\t2\t0.7\n"
        + "1:100:A:T\tS2\t50\t20\t1\t1\t2\t0.6\n"
        + "2:200:C:G\tS1\t50\t20\t1\t1\t2\t0.7\n",
        encoding="utf-8",
    )
    errs = validate_pyclone_vi_matrix(bad_tsv)
    assert any("total depth must be > 0" in e for e in errs)
    assert any("Incomplete sample matrix" in e for e in errs)

    # Vaxrank scale verification rejects out-of-[0, 1] prevalence (e.g., percentage 95.0)
    bad_res = tmp_path / "bad_scale.results.tsv"
    bad_res.write_text(
        "\t".join(PYCLONE_VI_RESULT_COLUMNS) + "\n1:100:A:T\tS1\t0\t95.0\t2.0\t0.99\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cellular_prevalence must be in"):
        parse_pyclone_vi_results(bad_res)

    # Reject non-nuclear mutation ID during Vaxrank TSV verification
    mt_res = tmp_path / "mt_bad.results.tsv"
    mt_res.write_text(
        "\t".join(PYCLONE_VI_RESULT_COLUMNS) + "\nMT:16519:T:C\tS1\t0\t0.85\t0.05\t0.99\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nuclear SNV key format"):
        verify_vaxrank_pyclone_vi_tsv(mt_res)


def test_real_zero_alt_recount_vs_uncalled_low_depth_chrY_and_shared_bam_rerun(tmp_path: Path) -> None:
    bam1, bai1, _ = _make_dummy_bam_and_index(tmp_path, "shared_t0")
    bam2, bai2, _ = _make_dummy_bam_and_index(tmp_path, "t1")
    segs = (
        CopyNumberInterval("1", 1, 10_000_000, major_cn=1, minor_cn=1),
        CopyNumberInterval("Y", 1, 10_000_000, major_cn=1, minor_cn=0),
    )
    # Same alignment URI entered under two different sample_ids -> separated as duplicate technical processing!
    s0 = SpecimenCopyNumberInput(
        sample_id="T0_orig",
        patient_id="PT_EDGE",
        genome_build="GRCh38",
        alignment_uri=str(bam1),
        index_uri=str(bai1),
        sex="female",
        purity=0.75,
        cn_segments=segs,
    )
    s0_same_bam = SpecimenCopyNumberInput(
        sample_id="T0_alias",
        patient_id="PT_EDGE",
        genome_build="GRCh38",
        alignment_uri=str(bam1),
        index_uri=str(bai1),
        sex="female",
        purity=0.75,
        cn_segments=segs,
    )
    s1 = SpecimenCopyNumberInput(
        sample_id="T1",
        patient_id="PT_EDGE",
        genome_build="GRCh38",
        alignment_uri=str(bam2),
        index_uri=str(bai2),
        sex="female",
        timepoint_index=1,
        timepoint_label="T1",
        purity=0.70,
        cn_segments=segs,
    )
    sel = separate_biological_samples([s0, s0_same_bam, s1])
    assert sel.ok
    assert len(sel.biological_samples) == 2
    assert len(sel.technical_reruns) == 1

    union = build_patient_snv_union(
        "PT_EDGE",
        sample_variants={
            "T1": [
                ("chr1", 1000, "A", "G"),  # Genuine 0-alt / 80-ref in T0 (relapse-emergent) -> RETAINED!
                ("chr1", 2000, "C", "T"),  # Low depth (5x < 10x) in T0 -> excluded (low_depth)!
                ("chrY", 3000, "G", "A"),  # chrY in female (normal_cn=0) -> excluded (zero_normal_cn)!
            ]
        },
    )
    recounts = [
        RecountRecord("1:1000:A:G", sel.biological_samples[0].sample_id, "1", 1000, "A", "G", 80, 0, callable=True),
        RecountRecord("1:1000:A:G", "T1", "1", 1000, "A", "G", 70, 30, callable=True),
        RecountRecord("1:2000:C:T", sel.biological_samples[0].sample_id, "1", 2000, "C", "T", 5, 0, callable=True),
        RecountRecord("1:2000:C:T", "T1", "1", 2000, "C", "T", 70, 30, callable=True),
        RecountRecord("Y:3000:G:A", sel.biological_samples[0].sample_id, "Y", 3000, "G", "A", 40, 10, callable=True),
        RecountRecord("Y:3000:G:A", "T1", "Y", 3000, "G", "A", 40, 10, callable=True),
    ]
    mat = build_pyclone_vi_matrix(union, sel, recounts, min_depth=10)
    assert mat.is_valid
    assert mat.retained_mutation_ids == ("1:1000:A:G",)
    t0_row = next(r for r in mat.rows if r.sample_id == sel.biological_samples[0].sample_id)
    assert (t0_row.ref_counts, t0_row.alt_counts) == (80, 0)

    excl_reasons = {}
    for ex in mat.excluded_loci:
        excl_reasons.setdefault(ex.mutation_id, set()).add(ex.reason)
    assert {"low_depth", "incomplete_sample_matrix"} <= excl_reasons["1:2000:C:T"]
    assert {"zero_normal_cn", "incomplete_sample_matrix"} <= excl_reasons["Y:3000:G:A"]

    # Explicit timepoint mismatch in PurityEvidenceRecord is rejected
    tp_rec = PurityEvidenceRecord(
        specimen_id="SPEC_X",
        estimates=(
            PurityEstimate(
                estimate_id="purple_t0",
                specimen=SpecimenIdentity(specimen_id="SPEC_X", aliquot_id="A1", collection_timepoint="T0"),
                assay="dna_wgs",
                quantity="dna_tumor_cell_fraction",
                units="fraction_of_cells",
                point_estimate=0.80,
                uncertainty=PurityUncertainty(status="point_only_unquantified"),
                method=PurityMethod(name="purple"),
                qc=PurityQC(status="pass"),
            ),
        ),
    )
    mismatched_tp = SpecimenCopyNumberInput(
        sample_id="S_T1",
        patient_id="PT_EDGE",
        genome_build="GRCh38",
        alignment_uri=str(bam2),
        specimen_id="SPEC_X",
        aliquot_id="A1",
        timepoint_index=1,
        timepoint_label="T1",
        purity_evidence=tp_rec,
    )
    sel_tp = separate_biological_samples([mismatched_tp])
    assert not sel_tp.ok
    assert any(err.code == "conflicting_purity" for err in sel_tp.errors)


# ---------------------------------------------------------------------------
# 7. Concurrent Independent Multi-Patient Execution
# ---------------------------------------------------------------------------


def test_concurrent_multi_patient_execution_isolation_and_thread_budget(tmp_path: Path) -> None:
    jobs: list[PatientPyCloneJob] = []
    for idx, (pid, chrom, pos_base) in enumerate((("PT_A", "chr1", 1000), ("PT_B", "chr2", 2000), ("PT_C", "chr3", 3000))):
        s1_bam, s1_bai, _ = _make_dummy_bam_and_index(tmp_path, f"{pid}_S1")
        s2_bam, s2_bai, _ = _make_dummy_bam_and_index(tmp_path, f"{pid}_S2")
        segs = (CopyNumberInterval(chrom, 1, 100_000, major_cn=1, minor_cn=1),)
        spec1 = SpecimenCopyNumberInput(
            sample_id=f"{pid}_T0",
            patient_id=pid,
            genome_build="GRCh38",
            alignment_uri=str(s1_bam),
            index_uri=str(s1_bai),
            purity=0.80,
            cn_segments=segs,
        )
        spec2 = SpecimenCopyNumberInput(
            sample_id=f"{pid}_T1",
            patient_id=pid,
            genome_build="GRCh38",
            alignment_uri=str(s2_bam),
            index_uri=str(s2_bai),
            timepoint_index=1,
            timepoint_label="T1",
            purity=0.70,
            cn_segments=segs,
        )
        sel = separate_biological_samples([spec1, spec2])
        union = build_patient_snv_union(
            pid,
            sample_variants={
                spec1.sample_id: [
                    (chrom, pos_base + 1, "A", "G"),
                    (chrom, pos_base + 2, "C", "T"),
                ]
            },
        )
        recounts = [
            RecountRecord(union.loci[0].mutation_id, spec1.sample_id, union.loci[0].contig, pos_base + 1, "A", "G", 60, 40),
            RecountRecord(union.loci[0].mutation_id, spec2.sample_id, union.loci[0].contig, pos_base + 1, "A", "G", 65, 35),
            RecountRecord(union.loci[1].mutation_id, spec1.sample_id, union.loci[1].contig, pos_base + 2, "C", "T", 92, 8),
            RecountRecord(union.loci[1].mutation_id, spec2.sample_id, union.loci[1].contig, pos_base + 2, "C", "T", 70, 30),
        ]
        mat = build_pyclone_vi_matrix(union, sel, recounts)
        assert mat.is_valid
        jobs.append(PatientPyCloneJob(patient_id=pid, matrix=mat, config=PyCloneVIFitConfig(seed=100 + idx, threads_per_fit=4)))

    cohort = run_patients_concurrently(
        jobs,
        tmp_path / "cohort_out",
        max_concurrent_patients=3,
        total_cpu_budget=6,
        executor=_synthetic_pyclone_vi_executor,
        vaxrank_clonality_module=_load_vaxrank_clonality_module(),
    )
    assert sorted(cohort.results_by_patient) == ["PT_A", "PT_B", "PT_C"]
    # 6 CPUs / 3 concurrent patients = 2 threads_per_fit max (never oversubscribes!)
    assert cohort.max_concurrent_patients == 3
    assert cohort.threads_per_fit == 2
    assert cohort.total_loci_retained == 6
    assert cohort.aggregate_throughput_loci_per_second > 0.0

    # Verify strict isolation: each patient's output contains ONLY its own samples & mutations
    for pid, expected_contig in (("PT_A", "1"), ("PT_B", "2"), ("PT_C", "3")):
        res = cohort.results_by_patient[pid]
        assert res.command_plan.threads_per_fit == 2
        assert res.export.results_tsv.parent == (tmp_path / "cohort_out" / pid).resolve()
        assert res.results.sample_ids == (f"{pid}_T0", f"{pid}_T1")
        assert all(r.mutation_id.startswith(f"{expected_contig}:") for r in res.results.rows)
        assert res.results.ancestry_inferred is False

    # Export standalone test helper round-trip
    standalone_export = export_pyclone_vi_for_vaxrank(
        cohort.results_by_patient["PT_A"].results,
        tmp_path / "standalone_export",
    )
    assert standalone_export.results_tsv.is_file()
    assert standalone_export.provenance_json.is_file()
    assert standalone_export.ancestry_inferred is False
