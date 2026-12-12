# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..llm import LLMRequest, get_llm
from ..logging_utils import timed
from ..models import Chunk, ChunkSummary
from ..prompts import SUMMARIZE_SYSTEM, summarize_chunk_prompt


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    settings = Settings.from_env()
    chunk = Chunk.model_validate(event["chunk"])
    llm = get_llm(settings)
    with timed("summarize_chunk", document_id=event.get("document_id"), chunk=chunk.index) as extra:
        resp = llm.complete(
            LLMRequest(
                task="summarize_chunk",
                system=SUMMARIZE_SYSTEM,
                prompt=summarize_chunk_prompt(chunk.text, chunk.index),
                max_tokens=settings.llm_max_tokens,
            )
        )
        extra.update(provider=resp.provider, input_tokens=resp.input_tokens, output_tokens=resp.output_tokens)
    return ChunkSummary(
        index=chunk.index,
        summary=resp.text.strip(),
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
    ).model_dump()
