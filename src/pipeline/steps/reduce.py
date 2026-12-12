# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..llm import LLMRequest, get_llm
from ..logging_utils import timed
from ..models import ChunkSummary
from ..prompts import REDUCE_SYSTEM, reduce_prompt


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    settings = Settings.from_env()
    parts = sorted((ChunkSummary.model_validate(p) for p in event["chunk_summaries"]), key=lambda p: p.index)
    usage = {"input_tokens": 0, "output_tokens": 0}
    with timed("reduce", document_id=event.get("document_id"), parts=len(parts)):
        if len(parts) == 1:
            return {"text": parts[0].summary, "usage": usage}
        resp = get_llm(settings).complete(
            LLMRequest(
                task="reduce_summaries",
                system=REDUCE_SYSTEM,
                prompt=reduce_prompt([p.summary for p in parts]),
                max_tokens=settings.llm_max_tokens,
            )
        )
    usage = {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
    return {"text": resp.text.strip(), "usage": usage}
