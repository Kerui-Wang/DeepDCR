"""Code-only PeriCare translation layer for DeepDCR.

This package intentionally ships without patient data, model weights, evidence-card
content, API keys, or generated clinical outputs.
"""

from .pipeline import PeriCarePipeline
from .schemas import DeepDCRResult, EvidenceCard, PeriCareOutput, PeriCareRequest

__all__ = [
    "DeepDCRResult",
    "EvidenceCard",
    "PeriCareOutput",
    "PeriCarePipeline",
    "PeriCareRequest",
]

__version__ = "0.2.0"
