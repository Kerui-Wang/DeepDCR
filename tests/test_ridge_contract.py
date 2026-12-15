"""The prediction boundary must work even without the optional ML stack."""

import json
from pathlib import Path

import pytest

from deepdcr_pericare.case_packet import build_public_deepdcr_result
from deepdcr_pericare.difficulty import CLINICAL, DIFFICULTY_THRESHOLD, MODEL_VERSION, MORPHOLOGY
from deepdcr_pericare.schemas import DeepDCRResult

ROOT = Path(__file__).resolve().parents[1]


def test_registry_schema_and_synthetic_output():
    schema = json.loads((ROOT / "configs/feature_schema.json").read_text(encoding="utf-8"))
    assert schema == {"clinical": list(CLINICAL), "morphology": list(MORPHOLOGY)}
    registry = (ROOT / "configs/model_registry.example.yaml").read_text(encoding="utf-8")
    assert f'difficulty_model: "{MODEL_VERSION}"' in registry
    assert f"difficulty_threshold: {DIFFICULTY_THRESHOLD}" in registry
    example = ROOT / "examples/synthetic_case/synthetic_prediction.json"
    result = build_public_deepdcr_result(json.loads(example.read_text(encoding="utf-8")))
    assert result.model_version == MODEL_VERSION
    assert result.surgical_difficulty_class == "difficult"


@pytest.mark.parametrize("p, expected", [
    (0.30855, "general"),
    (DIFFICULTY_THRESHOLD, "difficult"),
    (0.3086, "difficult"),  # Would flip if a rounded threshold of 0.309 were used.
])
def test_locked_threshold_is_not_rounded(p, expected):
    packet = {
        "case_id": "SYN-TEST",
        "deepdcr_outputs": {"model_version": "Ridge2", "surgical_difficulty_probability": p},
    }
    result = build_public_deepdcr_result(packet)
    assert result.surgical_difficulty_threshold == 0.308558315190382
    assert result.surgical_difficulty_class == expected
    assert result.model_version == "Ridge2"


def test_reject_mixed_model_settings():
    packet = {
        "case_id": "SYN-TEST",
        "model_version": "Ridge2",
        "surgical_difficulty_probability": 0.36,
        "surgical_difficulty_threshold": 0.40,
        "surgical_difficulty_class": "general",
    }
    with pytest.raises(ValueError, match="full-precision"):
        build_public_deepdcr_result(packet)
    with pytest.raises(ValueError, match="full-precision"):
        DeepDCRResult.model_validate(packet)
    packet.pop("surgical_difficulty_threshold")
    with pytest.raises(ValueError, match="class disagrees"):
        build_public_deepdcr_result(packet)
    with pytest.raises(ValueError, match="Conflicting"):
        build_public_deepdcr_result({
            **packet, "deepdcr_outputs": {"model_version": "legacy"},
        })


def test_legacy_packets_keep_their_own_threshold():
    packet = {"case_id": "SYN-TEST", "surgical_difficulty_probability": 0.36}
    with pytest.raises(ValueError, match="explicit"):
        build_public_deepdcr_result(packet)
    packet.update(model_version="legacy", surgical_difficulty_threshold=0.4)
    assert build_public_deepdcr_result(packet).surgical_difficulty_class == "general"
