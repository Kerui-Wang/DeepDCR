from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .audit import build_audit_record
from .privacy import assert_no_phi
from .prompting import build_prompt
from .schemas import PeriCareOutput, PeriCareRequest, ValidationReport
from .validators import validate_output


class CompletionProvider(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        ...


@dataclass
class GenerationResult:
    output: PeriCareOutput | None
    validation: ValidationReport
    audit: dict[str, Any]
    raw_response: str | None = None


class PeriCarePipeline:
    def __init__(
        self,
        provider: CompletionProvider | None = None,
        *,
        include_raw_response: bool = False,
    ):
        self.provider = provider
        self.include_raw_response = include_raw_response

    def prepare(self, request: PeriCareRequest) -> tuple[str, str]:
        payload = request.model_dump(mode="json")
        assert_no_phi(payload)
        return build_prompt(request)

    def generate(self, request: PeriCareRequest) -> GenerationResult:
        if self.provider is None:
            raise RuntimeError("A completion provider is required for generate()")

        system_prompt, user_prompt = self.prepare(request)
        raw, metadata = self.provider.complete(system_prompt, user_prompt)
        validated_output, report = validate_output(raw, request)
        output_payload = (
            validated_output.model_dump(mode="json") if validated_output else None
        )
        audit = build_audit_record(
            input_payload=request.model_dump(mode="json"),
            output_payload=output_payload,
            provider_metadata=metadata,
            validation=report.model_dump(mode="json"),
        )
        return GenerationResult(
            output=validated_output if report.passed else None,
            validation=report,
            audit=audit,
            raw_response=raw if self.include_raw_response else None,
        )
