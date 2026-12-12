# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from pathlib import Path

from pipeline.llm import MockLLM, set_llm
from pipeline.models import DocumentStatus
from pipeline.orchestrator import run_locally

from .conftest import no_sleep

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run(document_id, text):
    return run_locally({"document_id": document_id, "text": text}, sleep=no_sleep)


def test_completed_document(store, llm, make_doc):
    doc = make_doc()
    result = run(doc, (EXAMPLES / "quarterly_update.txt").read_text())
    assert result.status == "SUCCEEDED"
    record = store.get(doc)
    assert record.status is DocumentStatus.COMPLETED
    assert record.summary
    values = {e.value for e in record.extraction.entities}
    assert {"Priya Raman", "Acme Corp", "$3,400", "2026-10-03"} <= values
    assert record.usage["llm_calls"] == 2


def test_low_confidence_is_flagged_for_review(store, llm, make_doc):
    doc = make_doc()
    run(doc, (EXAMPLES / "vague_note.txt").read_text())
    assert store.get(doc).status is DocumentStatus.NEEDS_REVIEW


def test_long_document_fans_out_and_reduces(store, llm, make_doc, monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE_CHARS", "300")
    monkeypatch.setenv("CHUNK_OVERLAP_CHARS", "30")
    doc = make_doc()
    text = " ".join(f"Paragraph {i}: Northwind Labs reviewed item {i} with Acme Corp." for i in range(40))
    result = run(doc, text)
    assert result.status == "SUCCEEDED"
    tasks = [c.task for c in llm.calls]
    assert tasks.count("summarize_chunk") > 1
    assert tasks.count("reduce_summaries") == 1
    entered = [h for h in result.history if h["type"] == "StateEntered" and h["state"] == "SummarizeChunk"]
    assert len(entered) == tasks.count("summarize_chunk")
    assert store.get(doc).usage["llm_calls"] == len(llm.calls)


def test_transient_llm_errors_are_retried(store, make_doc):
    set_llm(MockLLM(fail_first=2))
    try:
        doc = make_doc()
        result = run(doc, "Northwind Labs met Acme Corp on 2026-10-03.")
    finally:
        set_llm(None)
    assert result.status == "SUCCEEDED"
    retries = [h for h in result.history if h["type"] == "Retry"]
    assert [h["error"] for h in retries] == ["LLMTransientError", "LLMTransientError"]


def test_malformed_json_is_retried(store, make_doc):
    set_llm(MockLLM(malformed_first=1))
    try:
        doc = make_doc()
        result = run(doc, "Northwind Labs met Acme Corp on 2026-10-03.")
    finally:
        set_llm(None)
    assert result.status == "SUCCEEDED"
    assert any(h["type"] == "Retry" and h["error"] == "LLMOutputError" for h in result.history)


def test_persistent_failure_is_recorded(store, make_doc):
    set_llm(MockLLM(fail_first=100))
    try:
        doc = make_doc()
        result = run(doc, "Some text.")
    finally:
        set_llm(None)
    assert result.status == "FAILED" and result.error == "PipelineFailed"
    record = store.get(doc)
    assert record.status is DocumentStatus.FAILED
    assert record.error["error"] == "LLMTransientError"


def test_validation_failure_is_recorded(store, llm, make_doc, monkeypatch):
    monkeypatch.setenv("MAX_DOCUMENT_CHARS", "10")
    doc = make_doc()
    result = run(doc, "This text is longer than ten characters.")
    assert result.status == "FAILED"
    assert store.get(doc).error["error"] == "ValidationError"
    assert llm.calls == []
