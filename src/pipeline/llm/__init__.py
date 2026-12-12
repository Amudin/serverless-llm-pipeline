# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from ..config import Settings
from .base import LLMClient, LLMRequest, LLMResponse, parse_json_output
from .mock import MockLLM

__all__ = ["LLMClient", "LLMRequest", "LLMResponse", "MockLLM", "get_llm", "parse_json_output", "set_llm"]

_override: LLMClient | None = None


def set_llm(client: LLMClient | None) -> None:
    global _override
    _override = client


def get_llm(settings: Settings | None = None) -> LLMClient:
    if _override is not None:
        return _override
    settings = settings or Settings.from_env()
    provider = settings.llm_provider
    if provider == "mock":
        return MockLLM()
    if provider == "bedrock":
        from .bedrock import BedrockLLM

        return BedrockLLM(settings.llm_model or "")
    if provider == "anthropic":
        from .anthropic_http import AnthropicLLM

        return AnthropicLLM(settings.llm_model or "")
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
