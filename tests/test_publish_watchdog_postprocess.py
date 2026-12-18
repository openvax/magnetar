"""Tests for streaming artifact publishing, hardware watchdog, and unified finalize postprocessing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from magnetar import cli
from magnetar.postprocess import (
    extract_coding_exons_bed,
    prefilter_germline_near_somatic,
    prefilter_vcf_to_bed,
    run_postprocess_pipeline,
    sanitize_sv_vcf_for_varcode,
)
from magnetar.publish import (
    ArtifactPolicy,
    ArtifactPublisher,
    GpuMetric,
    HardwareSnapshot,
    ResourceWatchdog,
    build_upload_argv,
    check_stage_output_nonempty,
    is_publishable_artifact,
    parse_nvidia_smi_csv,
)


class TestArtifactPublisherAndWatchdog(unittest.TestCase):
    def test_artifact_policy_blocks_bam_fastq_cellranger_bloat(self) -> None:
        self.assertFalse(is_publishable_artifact("align/tumor.bam"))
        self.assertFalse(is_publishable_artifact("align/tumor.bam.bai"))
        self.assertFalse(is_publishable_artifact("align/tumor.cram"))
        self.assertFalse(is_publishable_artifact("raw/R1.fastq.gz"))
        self.assertFalse(is_publishable_artifact("_work/scratch.tsv"))
        self.assertFalse(is_publishable_artifact("cellranger/SC_RNA_COUNTER_CS/outs.json"))
        self.assertFalse(is_publishable_artifact("make_examples/examples.tfrecord.gz"))
        self.assertFalse(is_publishable_artifact("ref/GRCh38.hifi.mmi"))

        # Curated final deliverables + logs + telemetry are allowed
        self.assertTrue(is_publishable_artifact("variants/COLO829.somatic.vcf.gz"))
        self.assertTrue(is_publishable_artifact("variants/COLO829.somatic.vcf.gz.tbi"))
        self.assertTrue(is_publishable_artifact("isovar/COLO829.isovar.csv"))
        self.assertTrue(is_publishable_artifact("topiary/COLO829.epitopes.tsv"))
        self.assertTrue(is_publishable_artifact("vaxrank/COLO829.tumor_board_dossier.json"))
        self.assertTrue(is_publishable_artifact("sleuth/COLO829.sleuth.md"))
        self.assertTrue(is_publishable_artifact("logs/stage_deepsomatic.log"))
        self.assertTrue(is_publishable_artifact("telemetry/metrics.jsonl"))

        # Optional RNA BAM opt-in
        self.assertTrue(is_publishable_artifact("rna/tumor_rna.bam", include_rna_bam=True))
        self.assertFalse(is_publishable_artifact("dna/tumor_dna.bam", include_rna_bam=True))

    def test_incremental_publisher_streams_only_final_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "run_out"
            dst = Path(td) / "bucket_mirror"
            (src / "variants").mkdir(parents=True)
            (src / "align").mkdir(parents=True)
            (src / "_work").mkdir(parents=True)
            (src / "logs").mkdir(parents=True)

            (src / "variants" / "somatic.vcf.gz").write_bytes(b"vcfdata")
            (src / "align" / "tumor.bam").write_bytes(b"huge_bam")
            (src / "_work" / "temp.tsv").write_text("temp\n", encoding="utf-8")
            (src / "logs" / "run.log").write_text("line1\n", encoding="utf-8")

            pub = ArtifactPublisher(src, dst, policy=ArtifactPolicy())
            r1 = pub.sync_now()
            self.assertEqual(set(r1.uploaded_files), {"variants/somatic.vcf.gz", "logs/run.log"})
            self.assertEqual(r1.skipped_excluded, 2)
            self.assertTrue((dst / "variants" / "somatic.vcf.gz").is_file())
            self.assertFalse((dst / "align" / "tumor.bam").exists())
            self.assertFalse((dst / "_work" / "temp.tsv").exists())

            # Second sync skips unchanged files
            r2 = pub.sync_now()
            self.assertEqual(r2.uploaded_files, ())
            self.assertEqual(r2.skipped_unchanged, 2)

            # Appending to log triggers incremental snapshot upload
            (src / "logs" / "run.log").write_text("line1\nline2\n", encoding="utf-8")
            r3 = pub.sync_now()
            self.assertEqual(r3.uploaded_files, ("logs/run.log",))
            self.assertEqual((dst / "logs" / "run.log").read_text(encoding="utf-8"), "line1\nline2\n")

    def test_build_upload_argv_schemes(self) -> None:
        gs = build_upload_argv("/tmp/a.tsv", "gs://my-bucket/run1/a.tsv")
        self.assertIn("gs://my-bucket/run1/a.tsv", gs)
        r2 = build_upload_argv(
            "/tmp/a.tsv",
            "r2://my-bucket/run1/a.tsv",
            env={"CLOUDFLARE_ACCOUNT_ID": "abc123"},
        )
        self.assertIn("https://abc123.r2.cloudflarestorage.com", r2)
        self.assertIn("s3://my-bucket/run1/a.tsv", r2)

    def test_nvidia_smi_parser_and_watchdog_bailout(self) -> None:
        gpus = parse_nvidia_smi_csv("0, 95, 18432, 23034, 68\n1, 12, 512, 23034, 42\n")
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].util_pct, 95.0)
        self.assertEqual(gpus[1].temp_c, 42.0)

        with tempfile.TemporaryDirectory() as td:
            metrics = Path(td) / "telemetry" / "metrics.jsonl"
            snaps = [
                HardwareSnapshot(
                    timestamp_utc="2026-12-17T20:00:00Z",
                    stage="align",
                    ram_total_gb=384.0,
                    ram_available_gb=320.0,
                    disk_total_gb=3000.0,
                    disk_free_gb=2800.0,
                    gpus=(GpuMetric(0, 80.0, 10000.0, 23034.0, 65.0),),
                ),
                HardwareSnapshot(
                    timestamp_utc="2026-12-17T20:01:00Z",
                    stage="deepsomatic",
                    ram_total_gb=384.0,
                    ram_available_gb=300.0,
                    disk_total_gb=3000.0,
                    disk_free_gb=12.0,
                ),
            ]
            idx = {"n": 0}

            def _fake_sampler(_scratch: str | Path, _stage: str) -> HardwareSnapshot:
                s = snaps[idx["n"]]
                idx["n"] += 1
                return s

            wd = ResourceWatchdog(td, metrics, min_free_disk_gb=30.0, sampler=_fake_sampler)
            wd.sample_once()
            self.assertFalse(wd.bailout_event.is_set())
            wd.sample_once()
            self.assertTrue(wd.bailout_event.is_set())
            self.assertIn("LOW_DISK", wd.violations[0])
            lines = metrics.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_check_stage_output_nonempty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.vcf"
            empty.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                check_stage_output_nonempty([empty], stage_name="deepsomatic")


class TestUnifiedFinalizePostprocess(unittest.TestCase):
    def test_unified_postprocess_runs_consensus_sleuth_benchmark_and_preserves_isovar_topiary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "COLO829_out"
            (root / "deepsomatic").mkdir(parents=True)
            (root / "severus").mkdir(parents=True)
            (root / "expression").mkdir(parents=True)

            somatic_vcf = root / "deepsomatic" / "COLO829.somatic.vcf"
            somatic_vcf.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
                "chr7\t140753336\t.\tA\tT\t99\tPASS\tANN=T|missense_variant|MODERATE|BRAF|ENSG00000157764\tGT:AF\t0/1:0.74\n",
                encoding="utf-8",
            )
            truth_vcf = Path(td) / "truth.vcf"
            truth_vcf.write_text(somatic_vcf.read_text(encoding="utf-8"), encoding="utf-8")

            sv_vcf = root / "severus" / "COLO829.somatic_sv.vcf"
            sv_vcf.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr9\t21970000\tsv1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=21990000\n",
                encoding="utf-8",
            )
            (root / "expression" / "gene_expression.tsv").write_text(
                "gene_symbol\ttpm\n"
                "MLANA\t210.0\nPMEL\t220.0\nTYR\t750.0\nDCT\t480.0\nSOX10\t310.0\n"
                "HLA-A\t190.0\nB2M\t320.0\n",
                encoding="utf-8",
            )

            res = run_postprocess_pipeline(
                root,
                sample="COLO829",
                cancer_type="SKCM",
                specimen_type="cell_line",
                mhc_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:06"),
                tumor_purity=1.0,
                truth_somatic_vcf=truth_vcf,
                execute_vaxrank=False,
            )

            self.assertEqual(res.sleuth_verdict, "PASS")
            self.assertIn("somatic_snv", res.benchmark_reports)
            bm_data = json.loads(Path(res.benchmark_reports["somatic_snv"]).read_text(encoding="utf-8"))
            self.assertEqual(bm_data["f1"], 1.0)
            self.assertIn("--output-isovar-csv", res.vaxrank_command)
            self.assertIn("--output-epitopes", res.vaxrank_command)
            self.assertIn("--output-neoepitope-report", res.vaxrank_command)
            self.assertIn("--output-tumor-board-dossier", res.vaxrank_command)
            self.assertIn("--mhc-predictor", res.vaxrank_command)
            self.assertTrue(Path(res.summary_path or "").is_file())

            # CLI finalize round-trip
            rc = cli.main(["finalize", str(root), "--sample", "COLO829", "--cancer-type", "SKCM", "--json"])
            self.assertEqual(rc, 0)

    def test_coding_exon_bed_extract_and_vcf_prefilter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gtf = root / "mini.gtf"
            gtf.write_text(
                'chr7\tHAVANA\tCDS\t140753300\t140753399\t.\t-\t0\tgene_id "ENSG00000157764";\n'
                'chr7\tHAVANA\tCDS\t140753380\t140753450\t.\t-\t0\tgene_id "ENSG00000157764";\n'
                'chr7\tHAVANA\texon\t1000\t1200\t.\t+\t.\tgene_id "ENSG_NONCODING";\n',
                encoding="utf-8",
            )
            bed = root / "coding_pad25.bed"
            out_bed, n_iv = extract_coding_exons_bed(gtf, bed, pad_bp=25)
            self.assertEqual(out_bed, bed.resolve())
            self.assertEqual(n_iv, 1)  # overlapping CDS merged into one padded interval!
            line = bed.read_text(encoding="utf-8").strip()
            self.assertEqual(line, "chr7\t140753274\t140753475")

            vcf_in = root / "wgs.vcf"
            vcf_in.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n"   # BRAF V600E inside CDS
                "chr7\t140753460\t.\tG\tA\t99\tPASS\t.\n"   # splice site within +25bp pad
                "chr7\t50000000\t.\tC\tT\t99\tPASS\t.\n",   # intergenic -> filtered out
                encoding="utf-8",
            )
            vcf_out = root / "coding.vcf"
            _, kept, total = prefilter_vcf_to_bed(vcf_in, bed, vcf_out)
            self.assertEqual(total, 3)
            self.assertEqual(kept, 2)
            out_txt = vcf_out.read_text(encoding="utf-8")
            self.assertIn("140753336", out_txt)
            self.assertIn("140753460", out_txt)
            self.assertNotIn("50000000", out_txt)

    def test_prefilter_germline_near_somatic_scopes_window_and_drops_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            som_vcf = root / "somatic.vcf"
            som_vcf.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n",
                encoding="utf-8",
            )
            germ_vcf = root / "germline.vcf"
            germ_vcf.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr7\t140753330\t.\tC\tG\t99\tPASS\t.\n"   # within +-10kb cis window -> keep
                "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n"   # exact somatic overlap -> drop!
                "chr7\t140753340\t.\tG\tA\t20\tLowQual\t.\n" # non-PASS -> drop
                "chr7\t50000000\t.\tT\tC\t99\tPASS\t.\n",   # distant germline -> drop
                encoding="utf-8",
            )
            out_vcf = root / "germline_som10kb.vcf"
            res = prefilter_germline_near_somatic(germ_vcf, som_vcf, out_vcf, pad_bp=10_000)
            self.assertEqual(res.somatic_loci_count, 1)
            self.assertEqual(res.kept_count, 1)
            self.assertEqual(res.dropped_somatic_overlap_count, 1)
            txt = out_vcf.read_text(encoding="utf-8")
            self.assertIn("140753330", txt)
            self.assertNotIn("140753336", txt)
            self.assertNotIn("140753340", txt)
            self.assertNotIn("50000000", txt)

    def test_sanitize_sv_vcf_for_varcode_rewrites_ref_n_resolved_ins(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sv_in = root / "severus.vcf"
            sv_in.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                "chr1\t140396\tsev_DEL0\tN\t<DEL>\t58.5\tPASS\tSVTYPE=DEL;SVLEN=595990\n"
                "chr1\t34802227\tsev_INS1\tN\tGGTTTGGTTGGTTT\t60\tPASS\tSVTYPE=INS;SVLEN=14\n"
                "chr1\t86871328\tsev_BND2\tN\tN]chr10:33097536]\t60\tPASS\tSVTYPE=BND\n",
                encoding="utf-8",
            )
            sv_out = root / "severus.sanitized.vcf"
            _, rewritten, total = sanitize_sv_vcf_for_varcode(sv_in, sv_out)
            self.assertEqual(total, 3)
            self.assertEqual(rewritten, 1)
            txt = sv_out.read_text(encoding="utf-8")
            self.assertIn("sev_DEL0\tN\t<DEL>", txt)
            self.assertIn("sev_INS1\tN\t<INS>", txt)
            self.assertIn("sev_BND2\tN\tN]chr10:33097536]", txt)


if __name__ == "__main__":
    unittest.main()
