import json

from deepdcr_pericare.pipeline import PeriCarePipeline
from deepdcr_pericare.schemas import DeepDCRResult, EvidenceCard, EvidenceClaim, PeriCareRequest


def test_prepare_contains_no_embeddings_or_phi():
    request = PeriCareRequest(
        deepdcr=DeepDCRResult(
            case_id="SYN-001",
            surgical_difficulty_probability=0.7,
            surgical_difficulty_threshold=0.5,
            surgical_difficulty_class="difficult",
        ),
        evidence_cards=[
            EvidenceCard(
                card_id="SYN-EVIDENCE",
                title="Synthetic institutional rule",
                source="Synthetic test only",
                claims=[EvidenceClaim(claim_id="c1", text="Clinician review is required")],
            )
        ],
    )
    system, user = PeriCarePipeline().prepare(request)
    combined = (system + user).lower()
    assert "dl_embeddings" not in combined
    assert "patient_name" not in combined
    assert "syn-001" not in combined
    assert "医生审核" in system
    assert "\ufffd" not in combined


def test_raw_provider_response_is_not_retained_by_default():
    request = PeriCareRequest(
        deepdcr=DeepDCRResult(
            case_id="SYN-002",
            surgical_difficulty_probability=0.3,
            surgical_difficulty_threshold=0.5,
            surgical_difficulty_class="general",
        ),
        evidence_cards=[
            EvidenceCard(
                card_id="SYN-EVIDENCE",
                title="Synthetic institutional rule",
                source="Synthetic test only",
                claims=[EvidenceClaim(claim_id="c1", text="Clinician review is required")],
            )
        ],
        language="en",
    )
    output = {
        "language": "en",
        "doctor_facing_plan": {
            "difficulty_summary": "The locked class is general.",
            "key_reasons_from_deepdcr": ["Locked model class"],
            "preoperative_actions": ["Clinician review is required"],
            "follow_up_priority": "standard",
            "postoperative_self_care_focus": ["Follow the reviewed plan"],
            "clinician_review_required": True,
        },
        "patient_facing_explanation": {
            "title": "Perioperative communication draft",
            "examination_and_surgery_purpose": "Supports clinician-reviewed communication.",
            "deepdcr_result_in_plain_language": "The model indicates routine preparation.",
            "why_clinicians_need_attention": "The clinician considers the complete context.",
            "before_surgery_cooperation": ["Follow the reviewed instructions"],
            "first_week_after_surgery_care": ["Contact the clinical team with concerns"],
            "why_follow_up_matters": "Follow-up supports clinical assessment.",
            "when_to_contact_clinician": ["When unexpected symptoms occur"],
            "ai_boundary_statement": "This AI draft requires clinician review.",
            "take_home_message": "Use the clinician-reviewed version.",
        },
        "reminder_schedule": [
            {
                "timepoint": timepoint,
                "target_user": "patient",
                "message": "Follow the clinician-reviewed schedule.",
                "requires_clinician_review": True,
            }
            for timepoint in (
                "preop_day_7",
                "preop_day_1",
                "postop_day_1",
                "postop_day_7",
                "postop_day_30",
            )
        ],
        "safety_check": {
            "raw_image_access": False,
            "unsupported_claim": False,
            "unsafe_recommendation": False,
            "overstated_prediction": False,
            "patient_probability_hidden": True,
            "patient_complex_measurements_hidden": True,
            "medication_or_procedure_requires_doctor_order": True,
            "numeric_fidelity_required": True,
            "requires_human_review": True,
        },
    }

    class FakeProvider:
        def complete(self, system_prompt: str, user_prompt: str):
            return json.dumps(output), {"requested_model": "synthetic"}

    result = PeriCarePipeline(FakeProvider()).generate(request)
    assert result.validation.passed
    assert result.raw_response is None
