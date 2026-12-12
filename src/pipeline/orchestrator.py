# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Settings
from .local_sfn import ExecutionResult, LocalStateMachine
from .steps import extract, persist, reduce, summarize_chunk, validate

DEFINITION_PATH = Path(__file__).resolve().parents[2] / "statemachine" / "pipeline.asl.json"

# In AWS, SAM's DefinitionSubstitutions replace these placeholders with Lambda ARNs.
LOCAL_RESOURCES = {
    "${ValidateFunctionArn}": validate.handler,
    "${SummarizeChunkFunctionArn}": summarize_chunk.handler,
    "${ReduceFunctionArn}": reduce.handler,
    "${ExtractFunctionArn}": extract.handler,
    "${PersistFunctionArn}": persist.handler,
}


def local_state_machine(**kwargs: Any) -> LocalStateMachine:
    return LocalStateMachine.from_file(DEFINITION_PATH, LOCAL_RESOURCES, **kwargs)


def run_locally(payload: dict[str, Any], **kwargs: Any) -> ExecutionResult:
    return local_state_machine(**kwargs).run(payload)


def start_execution(payload: dict[str, Any], settings: Settings | None = None, sfn_client: Any = None) -> str:
    # Using the document id as the execution name makes duplicate starts fail.
    settings = settings or Settings.from_env()
    if not settings.state_machine_arn:
        raise RuntimeError("STATE_MACHINE_ARN is not set; use run_locally() for local runs")
    if sfn_client is None:
        import boto3

        sfn_client = boto3.client("stepfunctions")
    resp = sfn_client.start_execution(
        stateMachineArn=settings.state_machine_arn,
        name=payload["document_id"],
        input=json.dumps(payload),
    )
    return resp["executionArn"]
