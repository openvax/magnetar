"""Tests for typed, instantiatable Stage classes, DefaultFastPipeline, and stage docs generation."""

from __future__ import annotations

from pathlib import Path

import pytest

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


def test_every_stage_class_is_instantiatable_with_valid_properties() -> None:
    assert len(ALL_STAGE_CLASSES) >= 25
    seen_ids: set[str] = set()
    for cls in ALL_STAGE_CLASSES:
        inst = cls()
        assert isinstance(inst, Stage)
        assert inst.stage_id
        assert inst.stage_id not in seen_ids
        seen_ids.add(inst.stage_id)
        assert inst.tool
        assert inst.summary
        assert inst.streaming_mode in ("stream_fifo", "stream_tee", "local_nvme", "in_memory")
        props = inst.properties_dict()
        assert props["tool"] == inst.tool


@pytest.mark.parametrize(
    ("manifest_name", "expected_patient_id", "required_stage_types", "forbidden_stage_types", "required_ids"),
    [
        pytest.param(
            "illumina_wes_rna.yaml",
            "PT01",
            (AlignShortReads, HolisticSleuth, RunOpenVax),
            (AlignLongReads,),
            (),
            id="illumina_wes_rna",
        ),
        pytest.param(
            "pacbio_wgs_kinnex.yaml",
            "COLO829",
            (AlignLongReads, CallGermlineDeepVariant, CallSomaticDeepSomatic, AlignAndQuantLongRNA),
            (),
            (),
            id="pacbio_wgs_kinnex",
        ),
        pytest.param(
            "multisite_multimodal.yaml",
            "PT42",
            (AlignShortReads, AlignLongReads, QuantSingleCellShortRNA, RepertoireTcrSift),
            (),
            ("reconcile_consensus", "holistic_sleuth", "run_openvax"),
            id="multisite_multimodal",
        ),
    ],
)
def test_default_fast_pipeline_adapts_to_example_manifest(
    manifest_name: str,
    expected_patient_id: str,
    required_stage_types: tuple[type[Stage], ...],
    forbidden_stage_types: tuple[type[Stage], ...],
    required_ids: tuple[str, ...],
) -> None:
    pipeline = DefaultFastPipeline.from_manifest(
        REPO_ROOT / "examples" / manifest_name,
        output_uri=f"gs://bucket/{expected_patient_id}",
        gpu=True,
    )
    assert pipeline.patient_id == expected_patient_id
    for stage_cls in required_stage_types:
        assert any(isinstance(s, stage_cls) for s in pipeline.stages)
    for stage_cls in forbidden_stage_types:
        assert not any(isinstance(s, stage_cls) for s in pipeline.stages)
    for stage_id in required_ids:
        assert stage_id in pipeline.stage_ids()
    if manifest_name == "pacbio_wgs_kinnex.yaml":
        assert any(isinstance(s, AlignLongReads) and s.preserves_methylation for s in pipeline.stages)
        assert any(isinstance(s, CallGermlineDeepVariant) and s.model_type == "PACBIO" for s in pipeline.stages)
        assert any(isinstance(s, CallSomaticDeepSomatic) and s.model_type == "PACBIO" for s in pipeline.stages)


def test_typed_stages_use_registry_versions_for_matching_tools() -> None:
    for cls in ALL_STAGE_CLASSES:
        stage = cls()
        if stage.tool in TOOL_CONTAINER_IMAGES:
            assert stage.container == TOOL_CONTAINER_IMAGES[stage.tool]
    assert CallGermlineDeepVariant().target_version == "1.8.0"
    assert CallSomaticDeepSomatic().target_version == "1.9.0"
    assert CallSomaticDeepSomatic(container="custom:latest").target_version is None


def test_image_table_covers_registry_and_stage_defaults() -> None:
    reference = render_stages_reference_markdown()
    table = reference.split("## Image defaults", 1)[1].split("## Detailed Stage Specifications", 1)[0]
    rows = {line.split("`")[1]: line for line in table.splitlines() if line.startswith("| `")}
    for name, image in TOOL_CONTAINER_IMAGES.items():
        assert f"`{image}`" in rows[name]
    for cls in ALL_STAGE_CLASSES:
        stage = cls()
        if stage.container != TOOL_CONTAINER_IMAGES.get(stage.tool):
            assert f"`{stage.container}`" in rows[stage.tool]


def test_stages_reference_markdown_matches_generated_docs() -> None:
    rendered = render_stages_reference_markdown()
    assert "AlignLongReads" in rendered
    assert "CallSomaticDeepSomatic" in rendered
    assert "HolisticSleuth" in rendered
    assert "RunOpenVax" in rendered
    docs_path = REPO_ROOT / "docs" / "stages.md"
    assert docs_path.is_file()
    assert docs_path.read_text(encoding="utf-8") == rendered
