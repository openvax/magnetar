"""Regression tests for Batch 5 fixes (#142-#149): prebaked bundle identity, CRAM handoffs,
Parabricks 4.8 flags, padded somatic shard reconciliation, CLI option honesty, placement contracts,
native BAM reset/mod QC, and non-deadlocking alignment pipelines.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import runner as magnetar_runner
from magnetar.cloud_pipeline import pins as evidence
from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import sharding, worker
from magnetar.io_architecture import build_native_htslib_binary, parse_inline_qc_json
from magnetar.placement import PlacementPool

REPO_ROOT = Path(__file__).resolve().parent.parent
BAM_RESET_C = REPO_ROOT / "magnetar" / "cloud_pipeline" / "bam_reset_fastq.c"
SA_STREAM_FIX_C = REPO_ROOT / "magnetar" / "cloud_pipeline" / "sa_stream_fix.c"


def _sha256_prefixed(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _make_cloud_data() -> dict:
    return {
        "normal": {"uri": "gs://b/normal.bam", "version": "101", "size": 50 << 30, "crc32c": "AAAA"},
        "tumor": {"uri": "gs://b/tumor.bam", "version": "102", "size": 50 << 30, "crc32c": "BBBB"},
        "rna": {"uri": "gs://b/rna.bam", "version": "103", "size": 8 << 30, "crc32c": "CCCC"},
        "ref": {"uri": "gs://b/ref.fa", "version": "201", "size": 3 << 30, "crc32c": "DDDD"},
        "gtf": {"uri": "gs://b/genes.gtf", "version": "301", "size": 2 << 30, "crc32c": "EEEE"},
    }


def _make_cloud_args(**overrides) -> SimpleNamespace:
    base = {
        "mode": "plan",
        "project": "demo-proj",
        "zone": "us-east1-b",
        "subnet": "private-east",
        "storage": "gs://demo-bucket/run",
        "image": "magnetar-smoke:local",
        "accelerator": "auto",
        "preferred_gpu": "G4",
        "pipeline_profile": "ultra",
        "somatic_shards": 6,
        "coding_first_shard": False,
        "coding_bed": None,
        "coding_intervals": None,
        "h100_subnet": None,
        "h100_provisioning": "flex_start",
        "g4_provisioning": "flex_start",
        "colocate_dna_region": False,
        "gpu_align": False,
        "gpu_align_chunks": 1,
        "use_gds": False,
        "wgs_format": "bam",
        "overlap_hiphase": None,
        "recover_translocations": False,
        "rna_antigen_subset": False,
        "retain_rna_subset": False,
        "include_sv_fusion_candidates": False,
        "personal_normal_refine": False,
        "pangenome_gfa": None,
        "stream_reads": False,
        "internal_ssh": True,
        "deepvariant_max_partitions": 2,
        "deepvariant_t4_cpus": None,
        "baked_env": None,
        "native_image": None,
        "native_image_id": None,
        "gcs_composite_parts": 0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------------------
# #142: Verified pre-baked bundle identity & ranking pin checks
# ---------------------------------------------------------------------------


def test_prebaked_bundle_identity_rejects_equal_size_gtf_alt_ref_stale_caches_and_pin_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    baked = tmp_path / "baked"
    baked.mkdir()
    ref_fa = baked / "ref.fa"
    ref_fai = baked / "ref.fa.fai"
    mmi = baked / "ref.map-hifi.mmi"
    gtf = baked / "genes.gtf"
    genes_bin = baked / "genes.bin"

    ref_fa.write_text(">chr1\nACGTACGTACGT\n", encoding="utf-8")
    ref_fai.write_text("chr1\t12\t6\t12\t13\n", encoding="utf-8")
    mmi.write_bytes(b"MMI_INDEX_BYTES")
    gtf_v1 = 'chr1\ttest\texon\t1\t10\t.\t+\t.\tgene_id "ENSG00001"; transcript_id "ENST00001";\n'
    gtf.write_text(gtf_v1, encoding="utf-8")
    genes_bin.write_bytes(b"PBFUSION_BIN_V1")

    identity = {
        "schema": worker.PREBAKED_BUNDLE_SCHEMA,
        "ref": {
            "uri": "gs://refs/grch38.fa",
            "version": "1001",
            "source_size": ref_fa.stat().st_size,
            "size": ref_fa.stat().st_size,
            "sha256": _sha256_prefixed(ref_fa),
            "fai_sha256": _sha256_prefixed(ref_fai),
            "contig_transform": "no_alt_intact",
            "contig_count": 1,
        },
        "indexes": {
            "map-hifi": {
                "file": "ref.map-hifi.mmi",
                "size": mmi.stat().st_size,
                "ref_sha256": _sha256_prefixed(ref_fa),
            }
        },
        "gtf": {
            "uri": "gs://refs/gencode.v49.gtf",
            "version": "2001",
            "size": gtf.stat().st_size,
            "sha256": _sha256_prefixed(gtf),
        },
        "pbfusion_cache": {
            "file": "genes.bin",
            "size": genes_bin.stat().st_size,
            "gtf_sha256": _sha256_prefixed(gtf),
        },
    }
    (baked / "bundle-identity.json").write_text(json.dumps(identity), encoding="utf-8")

    ref_item = {"uri": "gs://refs/grch38.fa", "version": "1001", "size": ref_fa.stat().st_size}
    gtf_item = {"uri": "gs://refs/gencode.v49.gtf", "version": "2001", "size": gtf.stat().st_size}

    # Exact match succeeds across reference, mmi, gtf, and genes.bin.
    assert worker.verify_prebaked_reference(baked, ref_item) is not None
    assert worker.verify_prebaked_mmi(baked, "map-hifi", active_ref_sha256=_sha256_prefixed(ref_fa)) == mmi
    assert worker.verify_prebaked_gtf(baked, gtf_item) is not None
    assert worker.verify_prebaked_pbfusion_cache(baked, active_gtf_sha256=_sha256_prefixed(gtf)) == genes_bin

    # Equal-size GTF substitution (different generation / content of identical byte length) MUST be rejected!
    gtf_v2_text = gtf_v1.replace("ENSG00001", "ENSG00002")
    assert len(gtf_v2_text) == len(gtf_v1)
    alt_gtf_file = tmp_path / "alt_genes.gtf"
    alt_gtf_file.write_text(gtf_v2_text, encoding="utf-8")
    gtf_item_swapped = {
        "uri": "gs://refs/gencode.v49.gtf",
        "version": "2002",
        "size": alt_gtf_file.stat().st_size,
    }
    assert worker.verify_prebaked_gtf(baked, gtf_item_swapped) is None

    # Preparing GTF with equal-size substitution fetches the new GTF and invalidates stale genes.bin.
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("MAGNETAR_PREBAKED_DIR", str(baked))
    monkeypatch.setattr(worker, "checked_fetch", lambda item, target: shutil.copyfile(alt_gtf_file, target))
    gtf_meta = worker.prepare_gtf_input(gtf_item_swapped, prebaked=True)
    assert gtf_meta["source"] == "fetched"
    assert Path("genes.gtf").read_text(encoding="utf-8") == gtf_v2_text
    assert worker.verify_prebaked_pbfusion_cache(baked) is None

    # Alternate reference rejects baked ref.fa AND stale .mmi.
    alt_ref = tmp_path / "alt_ref.fa"
    alt_ref.write_text(">chr1\nTTTTTTTTTTTT\n", encoding="utf-8")
    alt_ref_item = {"uri": "gs://refs/grch38_alt.fa", "version": "9999", "size": alt_ref.stat().st_size}
    assert worker.verify_prebaked_reference(baked, alt_ref_item) is None
    assert worker.verify_prebaked_mmi(baked, "map-hifi", active_ref_sha256=_sha256_prefixed(alt_ref)) is None

    # Legacy vs fast ranking package pins must fail loudly on mismatch.
    assert worker.verify_installed_ranking_pins(evidence.LATEST_PINS, installed_versions=evidence.LATEST_PINS) == evidence.LATEST_PINS
    with pytest.raises(ValueError, match="Pre-baked ranking package pin mismatch"):
        worker.verify_installed_ranking_pins(evidence.PINS, installed_versions=evidence.LATEST_PINS)


# ---------------------------------------------------------------------------
# #143: CRAM handoffs across fast (1 & 6 shards), legacy, and ultra
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_cram_reference_bound_decoding_for_phase_and_sharded_somatic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work = tmp_path / "cram_work"
    work.mkdir()
    monkeypatch.chdir(work)
    seq1 = "ACGT" * 250  # 1000 bp
    seq2 = "TGCA" * 250  # 1000 bp
    (work / "ref.fa").write_text(f">chr1\n{seq1}\n>chr2\n{seq2}\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", "ref.fa"], check=True)

    sam = "\n".join(
        [
            "@HD\tVN:1.6\tSO:coordinate",
            "@SQ\tSN:chr1\tLN:1000",
            "@SQ\tSN:chr2\tLN:1000",
            f"r_c1_a\t0\tchr1\t50\t60\t40=\t*\t0\t0\t{seq1[49:89]}\t{'I' * 40}",
            f"r_c1_b\t0\tchr1\t500\t60\t40=\t*\t0\t0\t{seq1[499:539]}\t{'I' * 40}",
            f"r_c2_a\t0\tchr2\t100\t60\t40=\t*\t0\t0\t{seq2[99:139]}\t{'I' * 40}",
        ]
    ) + "\n"
    subprocess.run(
        ["samtools", "view", "-C", "-T", "ref.fa", "--write-index", "-o", "normal.cram##idx##normal.cram.crai", "-"],
        input=sam.encode(),
        check=True,
    )

    # Full-genome decode for phase/germline/somatic produces indexed BAM with all 3 reads.
    decoded_full = worker.resolve_alignment_for_tool("normal", reference_fasta="ref.fa", decode_threads=2)
    assert decoded_full == "normal.bam"
    assert Path("normal.bam.bai").is_file()
    full_qnames = [
        ln.split("\t")[0]
        for ln in subprocess.check_output(["samtools", "view", "normal.bam"], text=True).splitlines()
    ]
    assert full_qnames == ["r_c1_a", "r_c1_b", "r_c2_a"]

    # Interval-sliced CRAM decode for fast somatic_shard extracts only reads overlapping shard.bed!
    Path("normal.bam").unlink()
    Path("normal.bam.bai").unlink()
    bed = work / "shard.bed"
    bed.write_text("chr1\t0\t200\n", encoding="utf-8")
    decoded_slice = worker.resolve_alignment_for_tool(
        "normal", reference_fasta="ref.fa", decode_threads=2, interval_bed=bed
    )
    assert decoded_slice == "normal.bam"
    slice_qnames = [
        ln.split("\t")[0]
        for ln in subprocess.check_output(["samtools", "view", "normal.bam"], text=True).splitlines()
    ]
    assert slice_qnames == ["r_c1_a"]


def test_cram_and_bam_edge_contracts_across_legacy_fast_and_ultra(tmp_path: Path):
    for profile, shards, roles_fn in (
        ("legacy", 1, lambda: (*benchmark.ALIGN, "germline", "somatic", "phase", "evidence", "rank")),
        ("fast", 1, lambda: benchmark.fast_roles(1)),
        ("fast", 6, lambda: benchmark.fast_roles(6)),
        ("ultra", 6, lambda: benchmark.ultra_roles(6)),
    ):
        for fmt in ("bam", "cram"):
            idx = "bai" if fmt == "bam" else "crai"
            args = _make_cloud_args(pipeline_profile=profile, somatic_shards=shards, wgs_format=fmt)
            spec = benchmark.build(tmp_path / f"{profile}_{shards}_{fmt}", roles_fn(), args, {"run_id": f"r-{profile}-{shards}-{fmt}"})
            st = spec.stage_map()
            if profile == "ultra":
                assert f"normal_shard_00.{fmt}" in st["normal"].outputs
                assert f"normal_shard_00.{fmt}.{idx}" in st["call_phase_shard_00"].inputs
            else:
                assert f"normal.{fmt}" in st["normal"].outputs
                assert f"normal.{fmt}.{idx}" in st["phase"].inputs
                assert f"tumor.{fmt}" in st["phase"].inputs
                if shards > 1:
                    assert f"normal.{fmt}" in st["somatic_shard_00"].inputs
                    assert f"tumor.{fmt}.{idx}" in st["somatic_shard_00"].inputs
                else:
                    assert f"normal.{fmt}" in st["somatic"].inputs
            # RNA always stays BAM.
            assert "rna.bam" in st["rna"].outputs


# ---------------------------------------------------------------------------
# #144: Parabricks 4.8 --interval-file, --use-gds gating, and flag probing
# ---------------------------------------------------------------------------


def test_parabricks_48_interval_file_and_flag_probe(tmp_path: Path):
    ds_bed = worker.pbrun(
        "deepsomatic", 2, host_gib=360, gpu="G4", cpus=96, sharded=True, interval_bed=Path("shard.bed")
    )
    assert "--interval-file" in ds_bed
    assert ds_bed[ds_bed.index("--interval-file") + 1] == "/work/shard.bed"
    assert "-L" not in ds_bed

    ds_chr = worker.pbrun(
        "deepsomatic", 2, host_gib=360, gpu="G4", cpus=96, sharded=True, interval_chroms=["chr1", "chr2"]
    )
    assert "--interval-file" not in ds_chr
    assert ["-L", "chr1", "-L", "chr2"] == [tok for i, tok in enumerate(ds_chr) if tok == "-L" or (i > 0 and ds_chr[i - 1] == "-L")]

    # Flag probing catches unsupported options against pinned binary --help output.
    fake_help = "usage: pbrun deepsomatic --mode --num-gpus --ref --in-tumor-bam --in-normal-bam --out-variants --interval-file --num-streams-per-gpu --num-cpu-threads-per-stream"
    flags = worker.probe_parabricks_tool_flags("deepsomatic", runner=lambda argv: fake_help)
    assert "--interval-file" in flags and "--use-gds" not in flags
    worker.validate_parabricks_flags("deepsomatic", ds_bed, supported_flags=flags)
    with pytest.raises(ValueError, match="does not support flag '--bogus-opt'"):
        worker.validate_parabricks_flags("deepsomatic", [*ds_bed, "--bogus-opt"], supported_flags=flags)
    with pytest.raises(ValueError, match="requires --gpuwrite"):
        worker.validate_parabricks_flags("minimap2", ["pbrun", "minimap2", "--use-gds"])

    # Runtime GDS auto-detection requires both loaded nvidia_fs kernel module and local NVMe scratch.
    from magnetar.io_architecture import ScratchStorageProfile, detect_gds_support

    fake_sys = tmp_path / "sys_module"
    fake_sys.mkdir()
    nvme_prof = ScratchStorageProfile("nvme", 0, ("-u",), 0, False, "/dev/md0", "nvme")
    ssd_prof = ScratchStorageProfile("ssd", 1, ("-b", "-1"), 1, True, "/dev/sda", "ssd")
    assert detect_gds_support(tmp_path, sys_module_root=fake_sys, storage_profile=nvme_prof) is False
    (fake_sys / "nvidia_fs").mkdir()
    assert detect_gds_support(tmp_path, sys_module_root=fake_sys, storage_profile=ssd_prof) is False
    assert detect_gds_support(tmp_path, sys_module_root=fake_sys, storage_profile=nvme_prof) is True


# ---------------------------------------------------------------------------
# #145: Padded fast somatic shards & deterministic boundary reconciliation
# ---------------------------------------------------------------------------


def test_padded_somatic_shards_and_boundary_reconciliation_with_zero_pass_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Default fast somatic_shards carries 5 kb overlap padding across intra-chromosomal cuts.
    default_shards = sharding.somatic_shards(6)
    assert all(s.padding_bp == sharding.DEFAULT_SOMATIC_PADDING_BP for s in default_shards)
    assert any(s.padded_regions != s.regions for s in default_shards)

    # Synthetic 3-shard split on chr1 (30,000 bp) with 500 bp padding.
    contigs = {"chr1": 30000}
    shards = sharding.somatic_shards(3, contig_lengths=contigs, padding_bp=500)
    assert len(shards) == 3
    specs = [s.to_genomic_shard_spec() for s in shards]
    # Order shards by genomic start so we place boundary variants on the exact cut between
    # left_shard and mid_shard, while right_shard serves as a valid zero-PASS shard.
    by_coord = sorted(shards, key=lambda s: s.regions[0][1])
    left_s, mid_s, right_s = by_coord
    cut = left_s.regions[0][2]  # 0-based cut; 1-based positions `cut` (left) and `cut + 1` (right).
    assert mid_s.regions[0][1] == cut
    assert right_s.regions[0][1] == mid_s.regions[0][2]

    hdr = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=30000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
    )
    # Include:
    #  - SNV immediately left of cut (pos `cut`, owned by left_s) emitted in BOTH left_s & mid_s
    #  - SNV immediately right of cut (pos `cut + 1`, owned by mid_s) emitted in BOTH left_s & mid_s
    #  - Cut-spanning deletion at pos `cut - 1` CAG>C (owned by left_s) represented with redundant suffix CAGT>CT in mid_s!
    #  - Filtered LowQual record (must be dropped)
    #  - right_s is a VALID ZERO-PASS shard (only LowQual + header)!
    left_vcf = tmp_path / f"{left_s.shard_id}.vcf.gz"
    mid_vcf = tmp_path / f"{mid_s.shard_id}.vcf.gz"
    right_vcf = tmp_path / f"{right_s.shard_id}.vcf.gz"
    for p, body in (
        (
            left_vcf,
            hdr
            + f"chr1\t{cut - 1}\t.\tCAG\tC\t55\tPASS\t.\tGT\t0/1\n"
            + f"chr1\t{cut}\t.\tA\tG\t60\tPASS\t.\tGT\t0/1\n"
            + f"chr1\t{cut + 1}\t.\tC\tT\t50\tPASS\t.\tGT\t0/1\n"
            + f"chr1\t{left_s.regions[0][1] + 50}\t.\tG\tA\t5\tLowQual\t.\tGT\t0/1\n",
        ),
        (
            mid_vcf,
            hdr
            + f"chr1\t{cut - 1}\t.\tCAGT\tCT\t55\tPASS\t.\tGT\t0/1\n"
            + f"chr1\t{cut}\t.\tA\tG\t60\tPASS\t.\tGT\t0/1\n"
            + f"chr1\t{cut + 1}\t.\tC\tT\t50\tPASS\t.\tGT\t0/1\n",
        ),
        (
            right_vcf,
            hdr + f"chr1\t{right_s.regions[0][1] + 50}\t.\tT\tC\t3\tLowQual\t.\tGT\t0/1\n",
        ),
    ):
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write(body)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    count = worker.gather_somatic_shards(
        [str(left_vcf), str(mid_vcf), str(right_vcf)],
        out_dir,
        cpus=2,
        shard_specs=[sp.to_dict() for sp in specs],
        contig_order=["chr1"],
    )
    assert count == 3
    with gzip.open(out_dir / "somatic.vcf.gz", "rt", encoding="utf-8") as fh:
        rows = [ln.strip().split("\t") for ln in fh if not ln.startswith("#")]
    assert [(r[0], int(r[1]), r[3], r[4], r[9]) for r in rows] == [
        ("chr1", cut - 1, "CAG", "C", "0/1"),
        ("chr1", cut, "A", "G", "0/1"),
        ("chr1", cut + 1, "C", "T", "0/1"),
    ]
    rec_meta = json.loads((out_dir / "somatic-reconciliation.json").read_text(encoding="utf-8"))
    assert rec_meta["boundary_padding_dropped"] == 3
    assert rec_meta["per_shard_kept"][right_s.shard_id] == 0
    if shutil.which("tabix"):
        assert (out_dir / "somatic.vcf.gz.tbi").is_file()


# ---------------------------------------------------------------------------
# #146: Coding-first, personal-normal rejection, and overlap-hiphase precedence
# ---------------------------------------------------------------------------


def test_cli_option_honesty_coding_first_and_overlap_hiphase_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # coding-first without BED -> rejected.
    with pytest.raises(ValueError, match="requires --coding-bed"):
        benchmark.build(
            tmp_path / "cf_nobed",
            benchmark.fast_roles(6),
            _make_cloud_args(pipeline_profile="fast", coding_first_shard=True),
            {"run_id": "cf1"},
        )
    # coding-first in ultra -> rejected.
    bed = tmp_path / "coding.bed"
    bed.write_text("chr1\t1000000\t2000000\nchr17\t7668400\t7687550\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only supported with --pipeline-profile fast"):
        benchmark.build(
            tmp_path / "cf_ultra",
            benchmark.ultra_roles(6),
            _make_cloud_args(pipeline_profile="ultra", coding_first_shard=True, coding_bed=bed),
            {"run_id": "cf2"},
        )
    # coding-first with BED in fast -> executes real priority + disjoint complementary partition!
    spec = benchmark.build(
        tmp_path / "cf_ok",
        benchmark.fast_roles(4),
        _make_cloud_args(pipeline_profile="fast", somatic_shards=4, coding_first_shard=True, coding_bed=bed),
        {"run_id": "cf3"},
    )
    st = spec.stage_map()
    assert st["somatic_shard_00"].params["shard_id"] == "shard_00_coding"
    coding_regs = [tuple(r) for r in json.loads(st["somatic_shard_00"].params["shard_regions_json"])]
    assert coding_regs == [("chr1", 1000000, 2000000), ("chr17", 7668400, 7687550)]
    all_specs = json.loads(st["somatic_gather"].params["shard_specs_json"])
    total_core = sum(e - s for sp in all_specs for _, s, e in sp["core_regions"])
    assert total_core == sum(sharding.GRCH38_CONTIG_LENGTHS.values())

    # personal-normal / pangenome-gfa rejected in cloud runner & launcher.
    with pytest.raises(ValueError, match="not wired into the cloud runner DAG"):
        benchmark.build(
            tmp_path / "pn",
            benchmark.ultra_roles(6),
            _make_cloud_args(personal_normal_refine=True),
            {"run_id": "pn1"},
        )
    with pytest.raises(ValueError, match="not wired into the cloud runner DAG"):
        launch_remote.build_cloud_workflow_command(
            launch_remote.build_parser().parse_args(
                [
                    "--manifest", "patient.yaml",
                    "--project", "p", "--subnet", "s", "--storage", "gs://b/p",
                    "--pangenome-gfa", "gs://h/g.gfa",
                ]
            )
        )

    # overlap_hiphase precedence: explicit CLI > MAGNETAR_OVERLAP_HIPHASE env > auto default.
    monkeypatch.setenv("MAGNETAR_OVERLAP_HIPHASE", "0")
    assert worker.should_overlap_hiphase({"overlap_hiphase": None}, 96) is False
    assert worker.should_overlap_hiphase({"overlap_hiphase": True}, 96) is True
    monkeypatch.setenv("MAGNETAR_OVERLAP_HIPHASE", "1")
    assert worker.should_overlap_hiphase({"overlap_hiphase": False}, 96) is False


# ---------------------------------------------------------------------------
# #147: Full-DAG placement contracts (remote rank, colocated DNA, pinned H100, stale region clear)
# ---------------------------------------------------------------------------


def test_placement_contracts_remote_rank_colocated_dna_and_pinned_h100(tmp_path: Path):
    data = _make_cloud_data()

    # 1. Pinned H100 full ultra DAG MUST succeed for CPU stages (normal/tumor/rna) and L4 rank_unified!
    h100_args = _make_cloud_args(
        pipeline_profile="ultra",
        accelerator="H100",
        h100_subnet="private-central",
        somatic_shards=2,
    )
    h100_spec = benchmark.build(
        tmp_path / "h100_dag", benchmark.ultra_roles(2), h100_args, {"run_id": "h100-full"}
    )
    h100_stages = h100_spec.stage_map()
    assert h100_stages["normal"].resources.gpu is None
    assert h100_stages["rna"].resources.gpu is None
    assert h100_stages["call_phase_shard_00"].resources.gpu == "H100"
    assert h100_stages["rank_unified"].resources.gpu == "L4"

    # 2. Bind full ultra DAG with remote rank_unified and exercise BOTH flows() and before_submit()!
    ultra_root = tmp_path / "ultra_remote"
    ultra_code = ultra_root / "code"
    ultra_root.mkdir()
    benchmark.prepare_code(ultra_code)
    ultra_args = _make_cloud_args(
        pipeline_profile="ultra",
        accelerator="auto",
        h100_subnet="private-central",
        somatic_shards=2,
    )
    ultra_spec = benchmark.build(ultra_root, benchmark.ultra_roles(2), ultra_args, {"run_id": "ultra-rem"})
    stages_dict = {s.stage_id: s.to_dict() for s in ultra_spec.stages}
    links = benchmark.handoffs(stages_dict, ultra_spec, ultra_args)
    rank_stage = ultra_spec.stage_map()["rank_unified"]
    rank_pool = benchmark.bind_stage(ultra_code, ultra_spec, rank_stage, ultra_args, data, links, stages_dict)
    assert isinstance(rank_pool, PlacementPool)
    # Home candidates MUST NOT retain stale compute_region='us-central1'!
    for _fn, plan in rank_pool.remaining:
        region = plan["candidates"][0]["region"]
        if region == "us-east1":
            assert "regional_transfer" not in plan
        else:
            assert region == "us-central1"
            assert "regional_transfer" in plan
    # Exercise inventory() and authorize() callbacks on the remote rank_unified plan!
    fake_rank_bindings = {
        fname: {
            "uri": f"gs://demo-bucket/run/{fname}",
            "version": "500",
            "size": 100 << 20,
            "verified": True,
            "sha256": "sha256:" + "a" * 64,
        }
        for fname in rank_stage.inputs
    }
    flows = list(rank_pool.flows(fake_rank_bindings))
    # Must include BOTH ref (3 GiB) AND gtf (2 GiB) external reads!
    flow_bytes = [f.size for f in flows if f.direction == "read"]
    assert data["ref"]["size"] in flow_bytes
    assert data["gtf"]["size"] in flow_bytes
    remote_plan = next(p for _, p in rank_pool.remaining if p["candidates"][0]["region"] == "us-central1")
    rank_pool.before_submit(remote_plan, fake_rank_bindings)
    xfer = json.loads((ultra_root / "regional-transfer-rank_unified.json").read_text(encoding="utf-8"))
    assert "gtf" in xfer["files"] and "ref" in xfer["files"]

    # 3. Remote ultra call_phase_shard candidates authorize cleanly without any manual colocation knob.
    shard_st = ultra_spec.stage_map()["call_phase_shard_00"]
    shard_pool = benchmark.bind_stage(ultra_code, ultra_spec, shard_st, ultra_args, data, links, stages_dict)
    assert isinstance(shard_pool, PlacementPool)
    assert shard_pool.before_submit is not None
    fake_shard_b = {
        fname: {
            "uri": f"gs://demo-bucket/run/{fname}",
            "version": "600",
            "size": 200 << 20,
            "verified": True,
            "sha256": "sha256:" + "b" * 64,
        }
        for fname in shard_st.inputs
    }
    rem_shard_plan = next(p for _, p in shard_pool.remaining if p["candidates"][0]["region"] == "us-central1")
    shard_pool.before_submit(rem_shard_plan, fake_shard_b)
    shard_xfer = json.loads((ultra_root / "regional-transfer-call_phase_shard_00.json").read_text(encoding="utf-8"))
    assert "ref" in shard_xfer["files"]


# ---------------------------------------------------------------------------
# #148: Native bam_reset_fastq & sa_stream_fix (FLAG 20, missing QUAL, mod types)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_native_bam_reset_and_sa_stream_fix_unmapped_reverse_qual_and_mod_classification(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("No C compiler installed")

    reset_bin, _ = build_native_htslib_binary(
        BAM_RESET_C, tmp_path / "bam_reset_fastq", define_use_htslib=True, allow_pure_c_fallback=False
    )
    sa_sam_bin = tmp_path / "sa_stream_fix_sam"
    subprocess.run([cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(SA_STREAM_FIX_C), "-o", str(sa_sam_bin)], check=True)
    sa_hts_bin, sa_mode = build_native_htslib_binary(
        SA_STREAM_FIX_C, tmp_path / "sa_stream_fix_hts", define_use_htslib=True, allow_pure_c_fallback=False
    )
    assert sa_mode == "htslib"

    sam = (
        "@HD\tVN:1.6\tSO:unknown\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        # FLAG 4 (unmapped forward) with 5mC call
        "r_f4_5mc\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tEFGH\tMM:Z:C+m,0;\tML:B:C,200\n"
        # FLAG 16 (mapped reverse) with adenine 6mA ONLY (must NOT increment mod_5mc_reads!)
        "r_f16_6ma\t16\tchr1\t10\t60\t4=\t*\t0\t0\tACGT\tEFGH\tMM:Z:A+a,0;\tML:B:C,210\n"
        # FLAG 20 (unmapped + reverse) -> MUST reverse-complement SEQ AAGG->CCTT and reverse QUAL IJKL->LKJI!
        "r_f20_unmap_rev\t20\t*\t0\t0\t*\t*\t0\t0\tAAGG\tIJKL\tMM:Z:C+m?;\tML:B:C\n"
        # FLAG 4 missing QUAL '*' + empty MM:Z: -> QUAL becomes BBBB matching samtools fastq, 0 mod counts!
        "r_noqual_empty_mm\t4\t*\t0\t0\t*\t*\t0\t0\tTGCA\t*\tMM:Z:\n"
    )
    bam_in = tmp_path / "mixed.bam"
    subprocess.run(["samtools", "view", "-bo", str(bam_in), "-"], input=sam.encode(), check=True)

    # Compare bam_reset_fastq output BYTE-FOR-BYTE against samtools reset | samtools fastq!
    native_fq = tmp_path / "native.fq"
    native_qc = tmp_path / "native.qc.json"
    subprocess.run(
        [str(reset_bin), "--input", str(bam_in), "--output", str(native_fq), "--qc-out", str(native_qc)],
        check=True,
    )
    ref_fq = subprocess.check_output(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"samtools reset -O bam,level=0 --no-PG {bam_in} | samtools fastq -T MM,ML,Mm,Ml -",
        ],
        text=True,
    )
    assert native_fq.read_text(encoding="utf-8") == ref_fq
    # Explicitly verify FLAG 20 read was reverse-complemented to CCTT / LKJI and missing QUAL became BBBB.
    lines = native_fq.read_text(encoding="utf-8").splitlines()
    recs = {lines[i].split("\t")[0]: (lines[i + 1], lines[i + 3]) for i in range(0, len(lines), 4)}
    assert recs["@r_f20_unmap_rev"] == ("CCTT", "LKJI")
    assert recs["@r_f16_6ma"] == ("ACGT", "HGFE")
    assert recs["@r_noqual_empty_mm"] == ("TGCA", "BBBB")

    # Verify accurate modification classification across bam_reset_fastq AND both sa_stream_fix modes!
    qc_reset = parse_inline_qc_json(native_qc)
    assert qc_reset.primary_reads == 4
    assert qc_reset.unmapped_reverse_reads == 1
    assert qc_reset.mod_metadata_reads == 3  # r_f4_5mc (C+m,0), r_f16_6ma (A+a,0), r_f20_unmap_rev (C+m?;)
    assert qc_reset.mod_any_reads == 2       # r_f4_5mc + r_f16_6ma (actual delta calls; NOT C+m?; or empty MM:Z:)
    assert qc_reset.mod_5mc_reads == 1       # ONLY r_f4_5mc!

    for label, binary, in_args in (
        ("sam-text", sa_sam_bin, []),
        ("htslib", sa_hts_bin, ["--input", str(bam_in)]),
    ):
        qc_out = tmp_path / f"sa_{label}.qc.json"
        if in_args:
            subprocess.run([str(binary), *in_args, "--no-stdout", "--qc-out", str(qc_out)], check=True)
        else:
            subprocess.run([str(binary), "--no-stdout", "--qc-out", str(qc_out)], input=sam, text=True, check=True)
        qc_sa = parse_inline_qc_json(qc_out)
        assert qc_sa.primary_reads == 4, label
        assert qc_sa.mod_metadata_reads == 3, label
        assert qc_sa.mod_any_reads == 2, label
        assert qc_sa.mod_5mc_reads == 1, label


# ---------------------------------------------------------------------------
# #149: Pipeline pipefail detection & non-deadlocking alignment consumer failure
# ---------------------------------------------------------------------------


def test_runner_pipefail_and_align_saturated_partition_abort_without_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Verify generated runner.py run_cmd catches producer failure after emitting valid output.
    from magnetar.planner import PipelineInputs, build_plan

    plan = build_plan(
        PipelineInputs(
            sample="P1",
            tumor_dna_ubam="t.ubam",
            dna_platform="pacbio_hifi",
            reference_fasta="ref.fa",
        ),
        output=str(tmp_path / "run_out"),
    )
    script_text = magnetar_runner.render_runplz_script(plan)
    assert '["bash", "-euo", "pipefail", "-c", cmd]' in script_text

    # Execute actual bash -euo pipefail check: producer emits valid SAM line then exits 7 -> MUST fail!
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", "(printf 'r1\\t4\\t*\\t0\\t0\\t*\\t*\\t0\\t0\\tACGT\\tIIII\\n'; exit 7) | cat >/dev/null"],
        check=False,
    )
    assert proc.returncode == 7

    # 2. Exercise worker.align() with a failing partition under a saturated queue (>100 batches):
    #    must abort promptly with zero deadlock, preserve stderr, and publish zero partial outputs.
    if shutil.which("samtools") is None:
        pytest.skip("samtools not installed")

    work = tmp_path / "align_abort"
    out_dir = tmp_path / "align_out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)
    (work / "ref.fa").write_text(">chr1\n" + "ACGT" * 250 + "\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", "ref.fa"], check=True)
    # Build input BAM with 120 reads (batch_records=1 in tiny mode -> >60 batches per partition >> queue maxsize=16).
    sam_lines = ["@HD\tVN:1.6\tSO:unknown"] + [
        f"read_{i}\t4\t*\t0\t0\t*\t*\t0\t0\t{'ACGT' * 10}\t{'I' * 40}" for i in range(120)
    ]
    subprocess.run(["samtools", "view", "-bo", "input.bam", "-"], input=("\n".join(sam_lines) + "\n").encode(), check=True)

    fake_mm2 = work / "fake_minimap2.py"
    fake_mm2.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '-d' in sys.argv:\n"
        "    open(sys.argv[sys.argv.index('-d') + 1], 'wb').write(b'MMI')\n"
        "    sys.exit(0)\n"
        "sys.stderr.write('SIMULATED_PARTITION_CRASH_42\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(42)\n",
        encoding="utf-8",
    )
    fake_mm2.chmod(0o755)
    monkeypatch.setenv("MAGNETAR_MINIMAP2_BIN", str(fake_mm2))

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="SIMULATED_PARTITION_CRASH_42"):
        worker.align("normal", out_dir, cpus=4, tiny=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"align() stalled/deadlocked for {elapsed:.1f}s"
    assert list(out_dir.glob("normal.*")) == []
