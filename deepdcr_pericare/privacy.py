from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


IDENTIFIER_KEY_PATTERNS = [
    r"(^|_)(name|patient_name|full_name)($|_)",
    r"(^|_)(mrn|medical_record|hospital_number|admission_number)($|_)",
    r"(^|_)(phone|mobile|email|address|postcode|zip)($|_)",
    r"(^|_)(dob|date_of_birth|birth_date|birthday)($|_)",
    r"(^|_)(national_id|passport|social_security|id_card)($|_)",
    r"(^|_)(accession|study_instance_uid|series_instance_uid|sop_instance_uid)($|_)",
    r"(^|_)(free_text|clinical_note|operative_note|discharge_note)($|_)",
]

PROHIBITED_PAYLOAD_KEY_PATTERNS = [
    r"(^|_)(raw_ct|dicom|pixel_data|image_path|overlay|heatmap|rendering)($|_)",
    r"(^|_)(dl_embedding|dl_embeddings|embedding|embeddings)($|_)",
]

FORBIDDEN_TEXT_PATTERNS = [
    r"\b\d{3}[- ]?\d{3}[- ]?\d{4}\b",  # common phone form
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    r"\b\d{3}-\d{2}-\d{4}\b",  # US SSN form
]


def _matches_any_key_pattern(key: str, patterns: list[str]) -> bool:
    normalized = key.strip().lower()
    return any(re.search(pattern, normalized) for pattern in patterns)


def _forbidden_key(key: str) -> bool:
    return _matches_any_key_pattern(
        key, IDENTIFIER_KEY_PATTERNS + PROHIBITED_PAYLOAD_KEY_PATTERNS
    )


def assert_no_phi(value: Any, path: str = "$") -> None:
    """Reject obvious identifiers and prohibited imaging/embedding payloads.

    This is a defensive release boundary, not a substitute for institutional
    de-identification and governance.
    """

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if _forbidden_key(key_text):
                raise ValueError(f"Forbidden field at {child_path}")
            assert_no_phi(child, child_path)
        return

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            assert_no_phi(child, f"{path}[{index}]")
        return

    if isinstance(value, str):
        for pattern in FORBIDDEN_TEXT_PATTERNS:
            if re.search(pattern, value, flags=re.IGNORECASE):
                raise ValueError(f"Potential identifier at {path}")



def assert_no_direct_identifiers(value: Any, path: str = "$") -> None:
    """Reject identifiers while allowing known internal fields to be minimized away."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if _matches_any_key_pattern(key_text, IDENTIFIER_KEY_PATTERNS):
                raise ValueError(f"Forbidden identifier field at {child_path}")
            assert_no_direct_identifiers(child, child_path)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            assert_no_direct_identifiers(child, f"{path}[{index}]")
        return
    if isinstance(value, str):
        for pattern in FORBIDDEN_TEXT_PATTERNS:
            if re.search(pattern, value, flags=re.IGNORECASE):
                raise ValueError(f"Potential identifier at {path}")


def sanitize_case_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    cleaned = cleaned.strip("-.")
    if not cleaned:
        raise ValueError("case_id is empty after sanitization")
    return cleaned[:64]
