# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ..errors import LLMError, LLMRateLimitError, LLMTransientError
from .base import LLMRequest, LLMResponse

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


_cached_secret: str | None = None


def _key_from_secret() -> str:
    global _cached_secret
    arn = os.environ.get("ANTHROPIC_API_KEY_SECRET_ARN", "")
    if not arn:
        return ""
    if _cached_secret is None:
        import boto3

        _cached_secret = boto3.client("secretsmanager").get_secret_value(SecretId=arn)["SecretString"].strip()
    return _cached_secret


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None, timeout: float = 60.0) -> None:
        if not model:
            raise ValueError("LLM_MODEL must be set when LLM_PROVIDER=anthropic")
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "") or _key_from_secret()
        if not self._api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        self._timeout = timeout

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = json.dumps(
            {
                "model": self._model,
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "system": request.system,
                "messages": [{"role": "user", "content": request.prompt}],
            }
        ).encode()
        req = urllib.request.Request(
            API_URL,
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": API_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise LLMRateLimitError("HTTP 429") from exc
            if exc.code >= 500:
                raise LLMTransientError(f"HTTP {exc.code}") from exc
            raise LLMError(f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMTransientError(str(exc)) from exc

        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            provider=self.name,
        )
