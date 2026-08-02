import pytest
from pydantic import ValidationError

from deepdcr_pericare.schemas import DeepDCRResult


def test_class_threshold_consistency():
    DeepDCRResult(
        case_id="SYN-1",
        surgical_difficulty_probability=0.7,
        surgical_difficulty_threshold=0.5,
        surgical_difficulty_class="difficult",
    )


def test_class_threshold_mismatch_fails():
    with pytest.raises(ValidationError):
        DeepDCRResult(
            case_id="SYN-1",
            surgical_difficulty_probability=0.7,
            surgical_difficulty_threshold=0.5,
            surgical_difficulty_class="general",
        )
