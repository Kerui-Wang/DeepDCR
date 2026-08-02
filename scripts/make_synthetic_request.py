#!/usr/bin/env python
"""Print a fully synthetic runtime example; no patient data are stored in the repo."""

from __future__ import annotations

import json

example = {
    "case_id": "SYNTHETIC-001",
    "surgical_side": "left",
    "deepdcr_outputs": {
        "surgical_difficulty_probability": 0.68,
        "surgical_difficulty_threshold": 0.50,
    },
    "morph_thick": {
        "lac_volume_mm3": 250.0,
        "nas_ipsi_volume_mm3": 7600.0,
        "maxilla_thickness_max_mm": 4.2,
    },
    "derived_flags": {
        "bone_window_burden": "higher",
        "nasal_corridor_space": "adequate",
        "follow_up_priority_seed": "enhanced",
    },
}

print(json.dumps(example, ensure_ascii=False, indent=2))
