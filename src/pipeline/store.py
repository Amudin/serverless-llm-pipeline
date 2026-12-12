# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from typing import Any, Protocol

from .config import Settings
from .models import DocumentRecord, DocumentStatus

_JSON_FIELDS = ("extraction", "usage", "error")


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DocumentStore(Protocol):
    def create(self, record: DocumentRecord) -> None: ...

    def get(self, document_id: str) -> DocumentRecord | None: ...

    def update(self, document_id: str, **fields: Any) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, record: DocumentRecord) -> None:
        with self._lock:
            if record.document_id in self._items:
                raise ValueError(f"document {record.document_id} already exists")
            self._items[record.document_id] = record.model_dump(mode="json")

    def get(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            item = self._items.get(document_id)
        return DocumentRecord.model_validate(item) if item else None

    def update(self, document_id: str, **fields: Any) -> None:
        with self._lock:
            item = self._items[document_id]
            item.update(_jsonable(fields))
            item["updated_at"] = utcnow()


class DynamoStore:
    # Nested fields are stored as JSON strings to avoid DynamoDB's Decimal conversion of floats.

    def __init__(self, table_name: str, resource: Any | None = None) -> None:
        if resource is None:
            import boto3

            resource = boto3.resource("dynamodb")
        self._table = resource.Table(table_name)

    def create(self, record: DocumentRecord) -> None:
        item = _encode(record.model_dump(mode="json"))
        self._table.put_item(Item=item, ConditionExpression="attribute_not_exists(document_id)")

    def get(self, document_id: str) -> DocumentRecord | None:
        item = self._table.get_item(Key={"document_id": document_id}, ConsistentRead=True).get("Item")
        return DocumentRecord.model_validate(_decode(item)) if item else None

    def update(self, document_id: str, **fields: Any) -> None:
        fields = _encode(_jsonable(fields))
        fields["updated_at"] = utcnow()
        names = {f"#k{i}": k for i, k in enumerate(fields)}
        values = {f":v{i}": v for i, v in enumerate(fields.values())}
        expr = "SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(fields)))
        self._table.update_item(
            Key={"document_id": document_id},
            UpdateExpression=expr,
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
            ConditionExpression="attribute_exists(document_id)",
        )


def _jsonable(fields: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, DocumentStatus):
            value = value.value
        elif hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        out[key] = value
    return out


def _encode(item: dict[str, Any]) -> dict[str, Any]:
    return {k: (json.dumps(v) if k in _JSON_FIELDS and v is not None else v) for k, v in item.items() if v is not None}


def _decode(item: dict[str, Any]) -> dict[str, Any]:
    return {k: (json.loads(v) if k in _JSON_FIELDS and isinstance(v, str) else v) for k, v in item.items()}


_override: DocumentStore | None = None
_default_memory = InMemoryStore()


def set_store(store: DocumentStore | None) -> None:
    global _override
    _override = store


def get_store(settings: Settings | None = None) -> DocumentStore:
    if _override is not None:
        return _override
    settings = settings or Settings.from_env()
    if settings.table_name:
        return DynamoStore(settings.table_name)
    return _default_memory
