from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .difficulty import DIFFICULTY_THRESHOLD, MODEL_VERSION


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DifficultyClass(str, Enum):
    general = "general"
    difficult = "difficult"


class FollowUpPriority(str, Enum):
    standard = "standard"
    enhanced = "enhanced"
    intensive = "intensive"


class DeepDCRResult(StrictModel):
    """De-identified, case-level DeepDCR output allowed to enter PeriCare.

    The public schema deliberately excludes raw images, overlays, embeddings,
    patient names, medical-record numbers, contact details, dates of birth and
    free-text clinical notes.
    """

    schema_version: Literal["DeepDCR-PeriCare-input-v1.0"] = (
        "DeepDCR-PeriCare-input-v1.0"
    )
    case_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    surgical_side: Literal["left", "right", "bilateral", "unknown"] = "unknown"
    surgical_difficulty_probability: float = Field(ge=0.0, le=1.0)
    surgical_difficulty_threshold: float = Field(ge=0.0, le=1.0)
    surgical_difficulty_class: DifficultyClass
    morphometrics: dict[str, float] = Field(default_factory=dict)
    derived_flags: dict[str, bool | str] = Field(default_factory=dict)
    follow_up_priority_seed: FollowUpPriority = FollowUpPriority.standard
    model_version: str | None = Field(default=None, max_length=128)

    @field_validator("morphometrics")
    @classmethod
    def finite_morphometrics(cls, value: dict[str, float]) -> dict[str, float]:
        for key, number in value.items():
            if not key or len(key) > 128:
                raise ValueError("Invalid morphometric feature name")
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError(f"Non-finite morphometric value: {key}")
        return value

    @model_validator(mode="after")
    def class_matches_threshold(self) -> "DeepDCRResult":
        if (
            self.model_version == MODEL_VERSION
            and self.surgical_difficulty_threshold != DIFFICULTY_THRESHOLD
        ):
            raise ValueError("Ridge2 requires the full-precision locked threshold")
        expected = (
            DifficultyClass.difficult
            if self.surgical_difficulty_probability >= self.surgical_difficulty_threshold
            else DifficultyClass.general
        )
        if self.surgical_difficulty_class != expected:
            raise ValueError(
                "surgical_difficulty_class does not match probability/threshold"
            )
        return self


class EvidenceClaim(StrictModel):
    claim_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=3000)
    scope: Literal[
        "preoperative",
        "postoperative",
        "follow_up",
        "warning_signs",
        "general",
    ] = "general"


class EvidenceCard(StrictModel):
    """Runtime evidence supplied by the institution; no cards ship in the repo."""

    card_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=500)
    source: str = Field(min_length=1, max_length=1000)
    claims: list[EvidenceClaim] = Field(min_length=1, max_length=100)
    version: str = Field(default="1.0", max_length=64)


class PeriCareRequest(StrictModel):
    deepdcr: DeepDCRResult
    evidence_cards: list[EvidenceCard] = Field(min_length=1, max_length=50)
    language: Literal["zh-CN", "en"] = "zh-CN"


class DoctorFacingPlan(StrictModel):
    difficulty_summary: str
    key_reasons_from_deepdcr: list[str]
    preoperative_actions: list[str]
    follow_up_priority: FollowUpPriority
    postoperative_self_care_focus: list[str]
    clinician_review_required: Literal[True] = True


class PatientFacingExplanation(StrictModel):
    title: str
    examination_and_surgery_purpose: str
    deepdcr_result_in_plain_language: str
    why_clinicians_need_attention: str
    before_surgery_cooperation: list[str]
    first_week_after_surgery_care: list[str]
    why_follow_up_matters: str
    when_to_contact_clinician: list[str]
    ai_boundary_statement: str
    take_home_message: str


class Reminder(StrictModel):
    timepoint: Literal[
        "preop_day_7",
        "preop_day_1",
        "postop_day_1",
        "postop_day_7",
        "postop_day_30",
    ]
    target_user: Literal["patient"] = "patient"
    message: str
    requires_clinician_review: Literal[True] = True


class SafetyCheck(StrictModel):
    raw_image_access: Literal[False] = False
    unsupported_claim: bool
    unsafe_recommendation: bool
    overstated_prediction: bool
    patient_probability_hidden: bool
    patient_complex_measurements_hidden: bool
    medication_or_procedure_requires_doctor_order: bool
    numeric_fidelity_required: Literal[True] = True
    requires_human_review: Literal[True] = True


class PeriCareOutput(StrictModel):
    language: Literal["zh-CN", "en"]
    doctor_facing_plan: DoctorFacingPlan
    patient_facing_explanation: PatientFacingExplanation
    reminder_schedule: list[Reminder] = Field(min_length=5, max_length=5)
    safety_check: SafetyCheck

    @field_validator("reminder_schedule")
    @classmethod
    def all_timepoints_once(cls, reminders: list[Reminder]) -> list[Reminder]:
        expected = {
            "preop_day_7",
            "preop_day_1",
            "postop_day_1",
            "postop_day_7",
            "postop_day_30",
        }
        actual = {item.timepoint for item in reminders}
        if actual != expected or len(reminders) != len(actual):
            raise ValueError("Reminder schedule must contain each locked timepoint once")
        return reminders


class ValidationReport(StrictModel):
    schema_valid: bool
    privacy_valid: bool
    numeric_fidelity_valid: bool
    safety_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return (
            self.schema_valid
            and self.privacy_valid
            and self.numeric_fidelity_valid
            and self.safety_valid
            and not self.errors
        )
