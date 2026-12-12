# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..errors import LLMError, LLMRateLimitError, LLMTransientError
from .base import LLMRequest, LLMResponse

_THROTTLE = {"ThrottlingException", "TooManyRequestsException", "ServiceQuotaExceededException"}
_TRANSIENT = {
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}


class BedrockLLM:
    name = "bedrock"

    def __init__(self, model_id: str, client: Any | None = None) -> None:
        if not model_id:
            raise ValueError("LLM_MODEL must be set to a Bedrock model id when LLM_PROVIDER=bedrock")
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime")
        self._client = client
        self._model_id = model_id

    def complete(self, request: LLMRequest) -> LLMResponse:
        from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

        try:
            resp = self._client.converse(
                modelId=self._model_id,
                system=[{"text": request.system}],
                messages=[{"role": "user", "content": [{"text": request.prompt}]}],
                inferenceConfig={"maxTokens": request.max_tokens, "temperature": request.temperature},
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in _THROTTLE:
                raise LLMRateLimitError(code) from exc
            if code in _TRANSIENT:
                raise LLMTransientError(code) from exc
            raise LLMError(code or str(exc)) from exc
        except (EndpointConnectionError, ReadTimeoutError) as exc:
            raise LLMTransientError(str(exc)) from exc

        content = resp["output"]["message"]["content"]
        text = "".join(block.get("text", "") for block in content)
        usage = resp.get("usage", {})
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("inputTokens", 0)),
            output_tokens=int(usage.get("outputTokens", 0)),
            provider=self.name,
        )
