# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pipeline.api import app as app_module
from pipeline.orchestrator import run_locally


@pytest.fixture
def client(store, llm, monkeypatch):
    monkeypatch.setattr(app_module, "run_locally", lambda payload: run_locally(payload, sleep=lambda s: None))
    return TestClient(app_module.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["orchestrator"] == "local"


def test_submit_then_poll(client):
    resp = client.post(
        "/documents", json={"title": "Update", "text": "Northwind Labs hired Priya Raman on 2026-10-03."}
    )
    assert resp.status_code == 202
    doc_id = resp.json()["document_id"]
    record = client.get(f"/documents/{doc_id}").json()
    assert record["status"] == "COMPLETED"
    assert record["title"] == "Update"
    assert any(e["value"] == "Priya Raman" for e in record["extraction"]["entities"])


def test_unknown_document_is_404(client):
    assert client.get("/documents/does-not-exist").status_code == 404


def test_blank_text_is_422(client):
    assert client.post("/documents", json={"text": "   "}).status_code == 422


def test_too_large_is_413(client, monkeypatch):
    monkeypatch.setattr(app_module, "settings", app_module.Settings(max_document_chars=5))
    assert client.post("/documents", json={"text": "123456"}).status_code == 413


def test_step_functions_mode_starts_execution(store, monkeypatch):
    started = {}

    def fake_start(payload, settings):
        started.update(payload)
        return "arn:aws:states:us-east-1:123456789012:execution:pipeline:" + payload["document_id"]

    monkeypatch.setattr(app_module, "settings", app_module.Settings(state_machine_arn="arn:aws:states:sm"))
    monkeypatch.setattr(app_module, "start_execution", fake_start)
    resp = TestClient(app_module.app).post("/documents", json={"text": "hello there"})
    assert resp.status_code == 202
    assert resp.json()["execution_arn"].endswith(started["document_id"])
    assert store.get(started["document_id"]).status.value == "PENDING"


def test_lambda_handler_with_api_gateway_event(store, llm, monkeypatch):
    monkeypatch.setattr(app_module, "run_locally", lambda payload: None)
    event = json.loads((Path(__file__).resolve().parents[1] / "events" / "submit_document.json").read_text())
    response = app_module.handler(event, None)
    assert response["statusCode"] == 202
    assert "document_id" in json.loads(response["body"])
