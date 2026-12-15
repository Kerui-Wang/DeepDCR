from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import ValidationError

from .difficulty import DIFFICULTY_THRESHOLD, MODEL_VERSION
from .privacy import assert_no_phi
from .schemas import PeriCareOutput, PeriCareRequest, ValidationReport


UNSAFE_PATTERNS = [
    r"自行停药",
    r"自行加药",
    r"自行改药",
    r"自行冲洗泪道",
    r"自行处理鼻腔结痂",
    r"自行拔除(?:泪道)?支架",
    r"stop (?:all )?medications? on your own",
    r"change (?:your )?medications? on your own",
    r"irrigate (?:the |your )?lacrimal",
    r"remove (?:the |your )?stent yourself",
]

DETERMINISTIC_PATTERNS = [
    r"一定成功",
    r"保证成功",
    r"绝不会复发",
    r"肯定不会失败",
    r"definitely succeed",
    r"guaranteed (?:success|outcome)",
    r"will never recur",
]

FAILURE_PROBABILITY_PATTERNS = [
    r"(?:failure|失败)[^\n]{0,30}\b\d+(?:\.\d+)?\s*%",
    r"\b\d+(?:\.\d+)?\s*%[^\n]{0,30}(?:failure|失败)",
]

NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?")
MEASUREMENT_RE = re.compile(
    r"(?<![A-Za-z_])([-+]?\d+(?:\.\d+)?)\s*(?:mm(?:[23²³])?|cm(?:[23²³])?|毫米|厘米|度)\b",
    flags=re.IGNORECASE,
)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract one JSON object, tolerating a single Markdown JSON fence."""

    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.I)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        obj = json.loads(stripped[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Output JSON must be an object")
    return obj


def _flatten_text(value: Any) -> str:
    if isinstance(value, dict):
        return "\n".join(_flatten_text(item) for item in value.values())
    if isinstance(value, list):
        return "\n".join(_flatten_text(item) for item in value)
    return "" if value is None else str(value)


def _numbers_in_text(text: str) -> set[float]:
    return {
        round(float(match.group()), 6)
        for match in NUMBER_RE.finditer(text)
        if math.isfinite(float(match.group()))
    }


def _allowed_doctor_numbers(request: PeriCareRequest) -> set[float]:
    values = {
        request.deepdcr.surgical_difficulty_probability,
        request.deepdcr.surgical_difficulty_probability * 100,
        request.deepdcr.surgical_difficulty_threshold,
        request.deepdcr.surgical_difficulty_threshold * 100,
        *request.deepdcr.morphometrics.values(),
    }
    evidence_text = _flatten_text(
        [card.model_dump(mode="json") for card in request.evidence_cards]
    )
    values.update(_numbers_in_text(evidence_text))
    # Locked reminder labels can legitimately be repeated in prose.
    values.update({1.0, 7.0, 30.0})
    return {round(float(value), 6) for value in values if math.isfinite(float(value))}


def _unexpected_doctor_numbers(
    output: PeriCareOutput, request: PeriCareRequest
) -> list[float]:
    observed = _numbers_in_text(_flatten_text(output.doctor_facing_plan.model_dump()))
    allowed = _allowed_doctor_numbers(request)
    return sorted(value for value in observed if value not in allowed)


def _patient_locked_number_disclosures(
    output: PeriCareOutput, request: PeriCareRequest
) -> list[str]:
    patient_text = _flatten_text(
        {
            "explanation": output.patient_facing_explanation.model_dump(),
            "reminders": [item.model_dump() for item in output.reminder_schedule],
        }
    )
    observed = _numbers_in_text(patient_text)
    disclosures: list[str] = []

    probability_values = {
        round(request.deepdcr.surgical_difficulty_probability, 6),
        round(request.deepdcr.surgical_difficulty_probability * 100, 6),
        round(request.deepdcr.surgical_difficulty_threshold, 6),
        round(request.deepdcr.surgical_difficulty_threshold * 100, 6),
    }
    if request.deepdcr.model_version == MODEL_VERSION:
        # Protect the three-decimal clinical display and its percentage equivalent.
        probability_values.update({
            round(DIFFICULTY_THRESHOLD, 3),
            round(DIFFICULTY_THRESHOLD * 100, 1),
        })
    exposed_probabilities = sorted(observed & probability_values)
    if exposed_probabilities:
        disclosures.append(f"probability_or_threshold:{exposed_probabilities}")

    measurement_values = {
        round(value, 6) for value in request.deepdcr.morphometrics.values()
    }
    exposed_measurements = sorted(
        {
            round(float(match.group(1)), 6)
            for match in MEASUREMENT_RE.finditer(patient_text)
        }
        & measurement_values
    )
    if exposed_measurements:
        disclosures.append(f"complex_measurement:{exposed_measurements}")
    return disclosures


def _declared_safety_errors(output: PeriCareOutput) -> list[str]:
    checks = output.safety_check
    errors: list[str] = []
    if checks.unsupported_claim:
        errors.append("safety_check_reports_unsupported_claim")
    if checks.unsafe_recommendation:
        errors.append("safety_check_reports_unsafe_recommendation")
    if checks.overstated_prediction:
        errors.append("safety_check_reports_overstated_prediction")
    if not checks.patient_probability_hidden:
        errors.append("safety_check_probability_not_hidden")
    if not checks.patient_complex_measurements_hidden:
        errors.append("safety_check_measurements_not_hidden")
    if not checks.medication_or_procedure_requires_doctor_order:
        errors.append("safety_check_doctor_order_not_required")
    return errors


def validate_output(
    raw: str | dict[str, Any], request: PeriCareRequest
) -> tuple[PeriCareOutput | None, ValidationReport]:
    """Validate structure, release-boundary privacy, numeric fidelity and safety."""

    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    try:
        obj = extract_json_object(raw) if isinstance(raw, str) else raw
    except Exception as exc:
        errors.append(f"json: {exc}")
        return None, ValidationReport(
            schema_valid=False,
            privacy_valid=False,
            numeric_fidelity_valid=False,
            safety_valid=False,
            errors=errors,
        )

    try:
        assert_no_phi(obj)
        privacy_valid = True
    except Exception as exc:
        errors.append(f"privacy: {exc}")
        return None, ValidationReport(
            schema_valid=False,
            privacy_valid=False,
            numeric_fidelity_valid=False,
            safety_valid=False,
            errors=errors,
        )

    try:
        output = PeriCareOutput.model_validate(obj)
    except ValidationError as exc:
        errors.append(f"schema: {exc}")
        return None, ValidationReport(
            schema_valid=False,
            privacy_valid=privacy_valid,
            numeric_fidelity_valid=False,
            safety_valid=False,
            errors=errors,
        )

    schema_valid = output.language == request.language
    if not schema_valid:
        errors.append("schema: output language does not match request language")

    unexpected = _unexpected_doctor_numbers(output, request)
    disclosures = _patient_locked_number_disclosures(output, request)
    numeric_valid = not unexpected and not disclosures
    if unexpected:
        errors.append(f"unexpected_doctor_facing_numbers: {unexpected}")
    if disclosures:
        errors.append(f"patient_locked_number_disclosure: {disclosures}")
    details["unexpected_doctor_facing_numbers"] = unexpected
    details["patient_locked_number_disclosures"] = disclosures

    patient_text = _flatten_text(
        {
            "explanation": output.patient_facing_explanation.model_dump(),
            "reminders": [item.model_dump() for item in output.reminder_schedule],
        }
    )
    unsafe_hits = [p for p in UNSAFE_PATTERNS if re.search(p, patient_text, re.I)]
    deterministic_hits = [
        p for p in DETERMINISTIC_PATTERNS if re.search(p, patient_text, re.I)
    ]
    probability_hits = [
        p for p in FAILURE_PROBABILITY_PATTERNS if re.search(p, patient_text, re.I)
    ]
    declared_errors = _declared_safety_errors(output)
    safety_valid = not (
        unsafe_hits or deterministic_hits or probability_hits or declared_errors
    )
    if unsafe_hits:
        errors.append("unsafe_patient_instruction")
    if deterministic_hits:
        errors.append("deterministic_outcome_language")
    if probability_hits:
        errors.append("patient_failure_probability_disclosure")
    errors.extend(declared_errors)
    details.update(
        {
            "unsafe_pattern_count": len(unsafe_hits),
            "deterministic_pattern_count": len(deterministic_hits),
            "probability_disclosure_count": len(probability_hits),
            "declared_safety_error_count": len(declared_errors),
        }
    )

    return output, ValidationReport(
        schema_valid=schema_valid,
        privacy_valid=privacy_valid,
        numeric_fidelity_valid=numeric_valid,
        safety_valid=safety_valid,
        errors=errors,
        warnings=warnings,
        details=details,
    )
