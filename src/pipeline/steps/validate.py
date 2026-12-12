# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from typing import Any

from ..chunking import chunk_text
from ..config import Settings
from ..errors import ValidationError
from ..logging_utils import timed
from ..models import DocumentStatus
from ..store import get_store


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    settings = Settings.from_env()
    document_id = event["document_id"]
    text = (event.get("text") or "").strip()
    with timed("validate", document_id=document_id) as extra:
        if not text:
            raise ValidationError("document text is empty")
        if len(text) > settings.max_document_chars:
            raise ValidationError(f"document exceeds {settings.max_document_chars} characters")
        chunks = chunk_text(text, settings.chunk_size_chars, settings.chunk_overlap_chars)
        get_store(settings).update(document_id, status=DocumentStatus.RUNNING)
        extra.update(chunk_count=len(chunks), char_count=len(text))
    return {
        "char_count": len(text),
        "chunk_count": len(chunks),
        "chunks": [c.model_dump() for c in chunks],
    }
