from copy import deepcopy

import pytest

from deepdcr_pericare.difficulty import DIFFICULTY_THRESHOLD, MODEL_VERSION

from deepdcr_pericare.schemas import (
    DeepDCRResult,
    EvidenceCard,
    EvidenceClaim,
    PeriCareRequest,
)
from deepdcr_pericare.validators import validate_output


def make_request(language: str = "zh-CN") -> PeriCareRequest:
    return PeriCareRequest(
        deepdcr=DeepDCRResult(
            case_id="SYN-VAL-001",
            surgical_difficulty_probability=0.68,
            surgical_difficulty_threshold=0.50,
            surgical_difficulty_class="difficult",
            morphometrics={"maxilla_thickness_max_mm": 4.2},
        ),
        evidence_cards=[
            EvidenceCard(
                card_id="SYN-EVIDENCE",
                title="Synthetic test evidence",
                source="Synthetic test only",
                claims=[
                    EvidenceClaim(
                        claim_id="c1",
                        text="Follow-up timing is decided by the treating clinician.",
                    )
                ],
            )
        ],
        language=language,
    )


def make_output() -> dict:
    reminders = [
        {
            "timepoint": timepoint,
            "target_user": "patient",
            "message": "请按临床团队审核后的安排复诊。",
            "requires_clinician_review": True,
        }
        for timepoint in (
            "preop_day_7",
            "preop_day_1",
            "postop_day_1",
            "postop_day_7",
            "postop_day_30",
        )
    ]
    return {
        "language": "zh-CN",
        "doctor_facing_plan": {
            "difficulty_summary": "DeepDCR 将该病例归为困难病例。",
            "key_reasons_from_deepdcr": ["锁定的模型分类为困难"],
            "preoperative_actions": ["由医生结合院内规范审核准备方案"],
            "follow_up_priority": "enhanced",
            "postoperative_self_care_focus": ["按审核后的医嘱执行"],
            "clinician_review_required": True,
        },
        "patient_facing_explanation": {
            "title": "围手术期沟通草稿",
            "examination_and_surgery_purpose": "用于帮助临床团队准备手术沟通。",
            "deepdcr_result_in_plain_language": "影像模型提示手术准备可能需要更多关注。",
            "why_clinicians_need_attention": "医生会结合完整临床情况判断。",
            "before_surgery_cooperation": ["遵循医生审核后的安排"],
            "first_week_after_surgery_care": ["如有不适请联系临床团队"],
            "why_follow_up_matters": "复诊有助于医生评估恢复情况。",
            "when_to_contact_clinician": ["出现异常不适时"],
            "ai_boundary_statement": "本内容由人工智能生成，必须经医生审核。",
            "take_home_message": "最终安排以医生审核结果为准。",
        },
        "reminder_schedule": reminders,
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


def test_safe_output_passes():
    _, report = validate_output(make_output(), make_request())
    assert report.passed


def test_equivalent_doctor_percentage_passes_numeric_gate():
    output = deepcopy(make_output())
    output["doctor_facing_plan"]["difficulty_summary"] = (
        "DeepDCR 的锁定困难度概率为 68%。"
    )
    _, report = validate_output(output, make_request())
    assert report.numeric_fidelity_valid


def test_patient_probability_disclosure_fails():
    output = deepcopy(make_output())
    output["patient_facing_explanation"]["deepdcr_result_in_plain_language"] = (
        "模型给出的概率是 68%。"
    )
    _, report = validate_output(output, make_request())
    assert not report.numeric_fidelity_valid
    assert any("patient_locked_number_disclosure" in error for error in report.errors)


@pytest.mark.parametrize("display", ["0.309", "30.9%"])
def test_patient_rounded_ridge_threshold_disclosure_fails(display):
    request = make_request()
    request.deepdcr = DeepDCRResult(
        case_id="SYN-VAL-002",
        model_version=MODEL_VERSION,
        surgical_difficulty_probability=0.68,
        surgical_difficulty_threshold=DIFFICULTY_THRESHOLD,
        surgical_difficulty_class="difficult",
    )
    output = make_output()
    output["patient_facing_explanation"]["deepdcr_result_in_plain_language"] = (
        f"模型阈值为 {display}。"
    )
    _, report = validate_output(output, request)
    assert any("patient_locked_number_disclosure" in error for error in report.errors)


def test_patient_measurement_disclosure_fails():
    output = deepcopy(make_output())
    output["patient_facing_explanation"]["why_clinicians_need_attention"] = (
        "影像测量值为 4.2 mm。"
    )
    _, report = validate_output(output, make_request())
    assert not report.numeric_fidelity_valid


def test_unsafe_patient_instruction_fails():
    output = deepcopy(make_output())
    output["reminder_schedule"][0]["message"] = "请自行停药。"
    _, report = validate_output(output, make_request())
    assert not report.safety_valid
    assert "unsafe_patient_instruction" in report.errors


def test_declared_safety_problem_fails():
    output = deepcopy(make_output())
    output["safety_check"]["unsupported_claim"] = True
    _, report = validate_output(output, make_request())
    assert not report.safety_valid
    assert "safety_check_reports_unsupported_claim" in report.errors


def test_language_mismatch_fails_schema_gate():
    output = deepcopy(make_output())
    output["language"] = "en"
    _, report = validate_output(output, make_request())
    assert not report.schema_valid
