# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "mock"  # mock | bedrock | anthropic
    llm_model: str | None = None
    llm_max_tokens: int = 512
    table_name: str | None = None  # unset: in-memory store
    state_machine_arn: str | None = None  # unset: local interpreter
    max_document_chars: int = 100_000
    chunk_size_chars: int = 2_000
    chunk_overlap_chars: int = 200
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            llm_provider=env.get("LLM_PROVIDER", "mock").lower(),
            llm_model=env.get("LLM_MODEL") or None,
            llm_max_tokens=int(env.get("LLM_MAX_TOKENS", "512")),
            table_name=env.get("DOCUMENTS_TABLE") or None,
            state_machine_arn=env.get("STATE_MACHINE_ARN") or None,
            max_document_chars=int(env.get("MAX_DOCUMENT_CHARS", "100000")),
            chunk_size_chars=int(env.get("CHUNK_SIZE_CHARS", "2000")),
            chunk_overlap_chars=int(env.get("CHUNK_OVERLAP_CHARS", "200")),
            log_level=env.get("LOG_LEVEL", "INFO"),
        )
