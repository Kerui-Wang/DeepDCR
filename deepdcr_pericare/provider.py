from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ProviderConfig:
    model: str
    api_key_env: str
    base_url: str | None = None
    timeout_seconds: float = 300.0
    max_output_tokens: int = 8000
    max_token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    temperature: float | None = None

    @property
    def api_key(self) -> str:
        value = os.getenv(self.api_key_env)
        if not value:
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")
        return value


class OpenAICompatibleProvider:
    """Minimal provider-neutral client; no provider or model is hard-coded."""

    def __init__(self, config: ProviderConfig):
        self.config = config

    def complete(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Install the optional runtime dependency: pip install openai"
            ) from exc

        client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
            max_retries=2,
        )
        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            self.config.max_token_parameter: self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            request_kwargs["temperature"] = self.config.temperature
        response = client.chat.completions.create(**request_kwargs)
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        metadata = {
            "requested_model": self.config.model,
            "returned_model": getattr(response, "model", None),
            "request_id": getattr(response, "_request_id", None),
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
        }
        return content, metadata
