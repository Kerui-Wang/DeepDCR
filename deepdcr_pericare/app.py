"""Optional Streamlit interface.

The app keeps input in memory and does not write case content unless the user
explicitly downloads a generated JSON file. It ships without patient data,
weights, evidence cards or API credentials.
"""

from __future__ import annotations

import json

import streamlit as st

from .case_packet import build_public_deepdcr_result


st.set_page_config(page_title="DeepDCR-PeriCare", layout="wide")
st.title("DeepDCR-PeriCare")
st.caption("Research-use code-only interface · clinician review required")

raw = st.text_area(
    "Paste a de-identified DeepDCR JSON object",
    height=360,
    placeholder="No patient data or raw images should be pasted here.",
)

if st.button("Validate and minimize"):
    try:
        obj = json.loads(raw)
        result = build_public_deepdcr_result(obj)
        st.success("Input passed the public privacy boundary.")
        st.json(result.model_dump(mode="json"))
    except Exception as exc:
        st.error(str(exc))
