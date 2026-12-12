# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import pytest

from pipeline.llm import MockLLM, set_llm
from pipeline.models import DocumentRecord, DocumentStatus
from pipeline.store import InMemoryStore, set_store, utcnow

_ENV_VARS = [
    "LLM_PROVIDER",
    "LLM_MODEL",
    "DOCUMENTS_TABLE",
    "STATE_MACHINE_ARN",
    "MAX_DOCUMENT_CHARS",
    "CHUNK_SIZE_CHARS",
    "CHUNK_OVERLAP_CHARS",
    "ANTHROPIC_API_KEY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def store():
    s = InMemoryStore()
    set_store(s)
    yield s
    set_store(None)


@pytest.fixture
def llm():
    client = MockLLM()
    set_llm(client)
    yield client
    set_llm(None)


@pytest.fixture
def make_doc(store):
    def _make(document_id: str = "doc-1") -> str:
        now = utcnow()
        store.create(
            DocumentRecord(document_id=document_id, status=DocumentStatus.PENDING, created_at=now, updated_at=now)
        )
        return document_id

    return _make


def no_sleep(_seconds: float) -> None:
    return None
