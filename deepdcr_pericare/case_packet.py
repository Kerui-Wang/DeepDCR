from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .privacy import assert_no_direct_identifiers, assert_no_phi, sanitize_case_id
from .schemas import DeepDCRResult, DifficultyClass, FollowUpPriority


PUBLIC_MORPHOMETRIC_ALLOWLIST = {
    "lac_volume_mm3",
    "lac_sphericity",
    "lac_equiv_diameter_mm",
    "lac_elongation_pca",
    "nas_ipsi_volume_mm3",
    "dist_lac_cent_to_nas_cent_mm",
    "bone_path_total_len_mm",
    "max_ipsi_volume_mm3",
    "max_ipsi_surface_area_mm2",
    "max_bone_burden_within_lac_dilate_mm3",
    "angle_maxilla_majoraxis_to_sagittal_deg",
    "maxilla_thickness_max_mm",
}

PUBLIC_FLAG_ALLOWLIST = {
    "bone_window_burden",
    "nasal_corridor_space",
    "lacrimal_sac_exposure",
    "difficulty_triage_seed",
    "follow_up_priority_seed",
    "maxilla_thickness_high_by_internal_p75",
    "bone_burden_high_by_internal_p75",
    "nasal_volume_low_by_internal_p25",
    "lacrimal_sac_volume_low_by_internal_p25",
    "lacrimal_sac_elongation_high_by_internal_p75",
}


def _flatten_flags(source: dict[str, Any]) -> dict[str, bool | str]:
    output: dict[str, bool | str] = {}
    for key, value in source.items():
        if key == "reason_flags" and isinstance(value, dict):
            for child_key, child_value in value.items():
                if child_key in PUBLIC_FLAG_ALLOWLIST and _safe_flag(child_value):
                    output[child_key] = child_value
        elif key in PUBLIC_FLAG_ALLOWLIST and _safe_flag(value):
            output[key] = value
    return output


def _safe_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value))


def build_public_deepdcr_result(source: dict[str, Any]) -> DeepDCRResult:
    """Convert an internal case packet into the public PeriCare input schema.

    Deliberately discarded: ``clinical``, ``dl_embeddings``, raw/derived image
    locations, internal reference distributions, labels and free text.
    """

    assert_no_direct_identifiers(source)
    deep_candidate = source.get("deepdcr_outputs", source.get("deepdcr", source))
    if not isinstance(deep_candidate, Mapping):
        raise ValueError("DeepDCR prediction block must be an object")
    deep = deep_candidate
    morph = source.get("morph_thick", source.get("morphometrics", {}))
    flags = source.get("derived_flags", {})

    if "case_id" not in source:
        raise ValueError("A pseudonymous case_id is required")

    probability = float(deep["surgical_difficulty_probability"])
    threshold = float(deep.get("surgical_difficulty_threshold", 0.5))
    class_value = (
        DifficultyClass.difficult
        if probability >= threshold
        else DifficultyClass.general
    )

    side = "unknown"
    source_side = source.get("surgical_side")
    if isinstance(source_side, str) and source_side.lower() in {
        "left",
        "right",
        "bilateral",
        "unknown",
    }:
        side = source_side.lower()

    public_morph = {
        key: float(value)
        for key, value in morph.items()
        if key in PUBLIC_MORPHOMETRIC_ALLOWLIST
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    public_flags = _flatten_flags(flags if isinstance(flags, dict) else {})

    follow_up_raw = str(
        public_flags.get("follow_up_priority_seed", "standard")
    ).lower()
    if follow_up_raw not in {"standard", "enhanced", "intensive"}:
        follow_up_raw = "standard"

    result = DeepDCRResult(
        case_id=sanitize_case_id(str(source["case_id"])),
        surgical_side=side,
        surgical_difficulty_probability=probability,
        surgical_difficulty_threshold=threshold,
        surgical_difficulty_class=class_value,
        morphometrics=public_morph,
        derived_flags=public_flags,
        follow_up_priority_seed=FollowUpPriority(follow_up_raw),
        model_version=(str(source["model_version"]) if source.get("model_version") else None),
    )
    assert_no_phi(result.model_dump(mode="json"))
    return result
