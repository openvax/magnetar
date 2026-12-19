"""Tests for typed, instantiatable Stage classes, DefaultFastPipeline, and stage docs generation."""

from __future__ import annotations

import unittest
from pathlib import Path

from magnetar.registry import TOOL_CONTAINER_IMAGES
from magnetar.stages import (
    ALL_STAGE_CLASSES,
    AlignAndQuantLongRNA,
    AlignLongReads,
    AlignShortReads,
    CallGermlineDeepVariant,
    CallSomaticDeepSomatic,
    DefaultFastPipeline,
    HolisticSleuth,
    QuantSingleCellShortRNA,
    RepertoireTcrSift,
    RunOpenVax,
    Stage,
    render_stages_reference_markdown,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestTypedStagesAndDefaultPipeline(unittest.TestCase):
    def test_every_stage_class_is_instantiatable_with_valid_properties(self) -> None:
        self.assertGreaterEqual(len(ALL_STAGE_CLASSES), 25)
        seen_ids: set[str] = set()
        for cls in ALL_STAGE_CLASSES:
            inst = cls()
            self.assertIsInstance(inst, Stage)
            self.assertTrue(inst.stage_id)
            self.assertNotIn(inst.stage_id, seen_ids)
            seen_ids.add(inst.stage_id)
            self.assertTrue(inst.tool)
            self.assertTrue(inst.summary)
            self.assertIn(inst.streaming_mode, ("stream_fifo", "stream_tee", "local_nvme", "in_memory"))
            props = inst.properties_dict()
            self.assertEqual(props["tool"], inst.tool)

    def test_default_fast_pipeline_adapts_to_all_three_example_manifests(self) -> None:
        # 1. Illumina WES + bulk RNA
        p1 = DefaultFastPipeline.from_manifest(
            REPO_ROOT / "examples" / "illumina_wes_rna.yaml",
            output_uri="gs://bucket/PT01",
            gpu=True,
        )
        self.assertEqual(p1.patient_id, "PT01")
        self.assertTrue(any(isinstance(s, AlignShortReads) for s in p1.stages))
        self.assertFalse(any(isinstance(s, AlignLongReads) for s in p1.stages))
        self.assertTrue(any(isinstance(s, HolisticSleuth) for s in p1.stages))
        self.assertTrue(any(isinstance(s, RunOpenVax) for s in p1.stages))

        # 2. PacBio HiFi WGS + Kinnex RNA
        p2 = DefaultFastPipeline.from_manifest(
            REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml",
            output_uri="gs://bucket/COLO829",
            gpu=True,
        )
        self.assertEqual(p2.patient_id, "COLO829")
        self.assertTrue(any(isinstance(s, AlignLongReads) and s.preserves_methylation for s in p2.stages))
        self.assertTrue(any(isinstance(s, CallGermlineDeepVariant) and s.model_type == "PACBIO" for s in p2.stages))
        self.assertTrue(any(isinstance(s, CallSomaticDeepSomatic) and s.model_type == "PACBIO" for s in p2.stages))
        self.assertTrue(any(isinstance(s, AlignAndQuantLongRNA) for s in p2.stages))

        # 3. Multi-site + multiple normals + short/long + scRNA + TIL VDJ
        p3 = DefaultFastPipeline.from_manifest(
            REPO_ROOT / "examples" / "multisite_multimodal.yaml",
            output_uri="gs://bucket/PT42",
            gpu=True,
        )
        self.assertEqual(p3.patient_id, "PT42")
        self.assertTrue(any(isinstance(s, AlignShortReads) for s in p3.stages))
        self.assertTrue(any(isinstance(s, AlignLongReads) for s in p3.stages))
        self.assertTrue(any(isinstance(s, QuantSingleCellShortRNA) for s in p3.stages))
        self.assertTrue(any(isinstance(s, RepertoireTcrSift) for s in p3.stages))
        self.assertIn("reconcile_consensus", p3.stage_ids())
        self.assertIn("holistic_sleuth", p3.stage_ids())
        self.assertIn("run_openvax", p3.stage_ids())

    def test_typed_stages_use_registry_versions_for_matching_tools(self) -> None:
        for cls in ALL_STAGE_CLASSES:
            stage = cls()
            if stage.tool in TOOL_CONTAINER_IMAGES:
                self.assertEqual(stage.container, TOOL_CONTAINER_IMAGES[stage.tool])
        self.assertEqual(CallGermlineDeepVariant().target_version, "1.8.0")
        self.assertEqual(CallSomaticDeepSomatic().target_version, "1.9.0")
        self.assertIsNone(CallSomaticDeepSomatic(container="custom:latest").target_version)

    def test_image_table_covers_registry_and_stage_defaults(self) -> None:
        reference = render_stages_reference_markdown()
        table = reference.split("## Image defaults", 1)[1].split("## Detailed Stage Specifications", 1)[0]
        rows = {line.split("`")[1]: line for line in table.splitlines() if line.startswith("| `")}
        for name, image in TOOL_CONTAINER_IMAGES.items():
            self.assertIn(f"`{image}`", rows[name])
        for cls in ALL_STAGE_CLASSES:
            stage = cls()
            if stage.container != TOOL_CONTAINER_IMAGES.get(stage.tool):
                self.assertIn(f"`{stage.container}`", rows[stage.tool])

    def test_stages_reference_markdown_matches_generated_docs(self) -> None:
        rendered = render_stages_reference_markdown()
        self.assertIn("AlignLongReads", rendered)
        self.assertIn("CallSomaticDeepSomatic", rendered)
        self.assertIn("HolisticSleuth", rendered)
        self.assertIn("RunOpenVax", rendered)
        docs_path = REPO_ROOT / "docs" / "stages.md"
        self.assertTrue(docs_path.is_file())
        self.assertEqual(docs_path.read_text(encoding="utf-8"), rendered)


if __name__ == "__main__":
    unittest.main()
