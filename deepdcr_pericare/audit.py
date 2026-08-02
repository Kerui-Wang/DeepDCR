from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_audit_record(
    *,
    input_payload: dict[str, Any],
    output_payload: dict[str, Any] | None,
    provider_metadata: dict[str, Any] | None,
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Create a hash-only audit record that does not duplicate case content."""

    return {
        "schema_version": "DeepDCR-PeriCare-audit-v1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_sha256": canonical_sha256(input_payload),
        "output_sha256": (
            canonical_sha256(output_payload) if output_payload is not None else None
        ),
        "provider_metadata": provider_metadata or {},
        "validation": validation,
    }
