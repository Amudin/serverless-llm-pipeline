# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..llm import LLMRequest, get_llm, parse_json_output
from ..logging_utils import timed
from ..models import Extraction
from ..prompts import EXTRACT_SYSTEM, extract_prompt

# The summary covers the rest of a long document.
MAX_EXTRACT_CHARS = 8_000


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    settings = Settings.from_env()
    text = event["text"][:MAX_EXTRACT_CHARS]
    summary = event.get("summary", {}).get("text", "")
    with timed("extract", document_id=event.get("document_id")) as extra:
        resp = get_llm(settings).complete(
            LLMRequest(
                task="extract_entities",
                system=EXTRACT_SYSTEM,
                prompt=extract_prompt(text, summary),
                max_tokens=max(settings.llm_max_tokens, 1024),
            )
        )
        extraction = parse_json_output(resp.text, Extraction)
        extra.update(entities=len(extraction.entities), confidence=extraction.confidence)
    result = extraction.model_dump()
    result["usage"] = {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
    return result
