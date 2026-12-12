# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from pipeline.models import DocumentRecord, DocumentStatus, Extraction
from pipeline.store import DynamoStore, utcnow


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with mock_aws():
        resource = boto3.resource("dynamodb")
        resource.create_table(
            TableName="docs",
            KeySchema=[{"AttributeName": "document_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "document_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        yield DynamoStore("docs", resource=resource)


def test_round_trip_with_floats_and_nested_fields(table):
    now = utcnow()
    table.create(DocumentRecord(document_id="d1", status=DocumentStatus.PENDING, created_at=now, updated_at=now))
    extraction = Extraction(title="T", entities=[{"type": "person", "value": "Priya Raman"}], confidence=0.87)
    table.update("d1", status=DocumentStatus.COMPLETED, summary="s", extraction=extraction, usage={"llm_calls": 2})

    record = table.get("d1")
    assert record.status is DocumentStatus.COMPLETED
    assert record.extraction.confidence == pytest.approx(0.87)
    assert record.extraction.entities[0].value == "Priya Raman"
    assert record.usage == {"llm_calls": 2}


def test_create_is_idempotent_guarded(table):
    now = utcnow()
    record = DocumentRecord(document_id="d1", status=DocumentStatus.PENDING, created_at=now, updated_at=now)
    table.create(record)
    with pytest.raises(ClientError):
        table.create(record)


def test_missing_document(table):
    assert table.get("nope") is None
    with pytest.raises(ClientError):
        table.update("nope", status=DocumentStatus.RUNNING)
