# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class DocumentStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED = "FAILED"


class SubmitDocumentRequest(BaseModel):
    text: str = Field(..., description="Raw document text to analyse.")
    title: str | None = Field(None, max_length=200)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value


class Chunk(BaseModel):
    index: int
    text: str
    start: int
    end: int


class ChunkSummary(BaseModel):
    index: int
    summary: str
    input_tokens: int = 0
    output_tokens: int = 0


class Entity(BaseModel):
    type: str = Field(..., description="person | organization | date | money | email | location | other")
    value: str


class Extraction(BaseModel):
    title: str
    topics: list[str] = Field(default_factory=list, max_length=10)
    entities: list[Entity] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)


class DocumentRecord(BaseModel):
    document_id: str
    status: DocumentStatus
    title: str | None = None
    created_at: str
    updated_at: str
    execution_arn: str | None = None
    summary: str | None = None
    extraction: Extraction | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    error: dict | None = None
