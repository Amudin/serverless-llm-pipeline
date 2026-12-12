# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..logging_utils import log
from ..models import DocumentStatus, Extraction
from ..store import get_store


def _total_usage(event: dict[str, Any]) -> dict[str, int]:
    total = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0}
    for part in event.get("chunk_summaries") or []:
        total["input_tokens"] += part.get("input_tokens", 0)
        total["output_tokens"] += part.get("output_tokens", 0)
        total["llm_calls"] += 1
    for key in ("summary", "extraction"):
        usage = (event.get(key) or {}).get("usage") or {}
        if usage.get("input_tokens") or usage.get("output_tokens"):
            total["llm_calls"] += 1
        total["input_tokens"] += usage.get("input_tokens", 0)
        total["output_tokens"] += usage.get("output_tokens", 0)
    return total


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    settings = Settings.from_env()
    document_id = event["document_id"]
    status = DocumentStatus(event.get("final_status", "COMPLETED"))
    store = get_store(settings)

    if status is DocumentStatus.FAILED:
        error = event.get("error") or {}
        store.update(document_id, status=status, error={"error": error.get("Error"), "cause": error.get("Cause")})
        log("document_failed", document_id=document_id, error=error.get("Error"))
        return {"document_id": document_id, "status": status.value}

    extraction = Extraction.model_validate(event["extraction"])
    usage = _total_usage(event)
    store.update(
        document_id,
        status=status,
        summary=event["summary"]["text"],
        extraction=extraction,
        usage=usage,
    )
    log("document_persisted", document_id=document_id, status=status.value, **usage)
    return {"document_id": document_id, "status": status.value}
