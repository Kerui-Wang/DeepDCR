from deepdcr_pericare.case_packet import build_public_deepdcr_result


def test_internal_payload_is_minimized():
    source = {
        "case_id": "SYNTHETIC-001",
        "surgical_side": "left",
        "deepdcr_outputs": {
            "surgical_difficulty_probability": 0.7,
            "surgical_difficulty_threshold": 0.5,
        },
        "morph_thick": {
            "lac_volume_mm3": 250.0,
            "not_public": 999.0,
        },
        "derived_flags": {"bone_window_burden": "higher"},
        "clinical": {"age": 60, "sex": "female"},
        "dl_embeddings": {"dl_00": 0.123},
    }
    result = build_public_deepdcr_result(source)
    assert result.case_id == "SYNTHETIC-001"
    assert result.surgical_difficulty_class.value == "difficult"
    assert result.morphometrics == {"lac_volume_mm3": 250.0}
    dumped = result.model_dump_json()
    assert "not_public" not in dumped
    assert "clinical" not in dumped
    assert "dl_embeddings" not in dumped


def test_public_schema_input_is_accepted():
    source = {
        "case_id": "SYNTHETIC-002",
        "surgical_difficulty_probability": 0.4,
        "surgical_difficulty_threshold": 0.5,
        "morphometrics": {"lac_volume_mm3": 200.0},
    }
    result = build_public_deepdcr_result(source)
    assert result.surgical_difficulty_class.value == "general"


def test_free_text_flag_is_discarded():
    source = {
        "case_id": "SYNTHETIC-003",
        "model_version": "Ridge2",
        "deepdcr_outputs": {"surgical_difficulty_probability": 0.4},
        "derived_flags": {"bone_window_burden": "free text with spaces"},
    }
    result = build_public_deepdcr_result(source)
    assert result.derived_flags == {}
