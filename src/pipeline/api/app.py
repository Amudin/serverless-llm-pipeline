# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, status
from mangum import Mangum

from .. import __version__
from ..config import Settings
from ..logging_utils import get_logger, log
from ..models import DocumentRecord, DocumentStatus, SubmitDocumentRequest
from ..orchestrator import run_locally, start_execution
from ..store import get_store, utcnow

settings = Settings.from_env()
get_logger(settings.log_level)

app = FastAPI(title="Serverless LLM Document Pipeline", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    mode = "step-functions" if settings.state_machine_arn else "local"
    return {"status": "ok", "orchestrator": mode, "llm_provider": settings.llm_provider}


@app.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def submit_document(body: SubmitDocumentRequest, background: BackgroundTasks) -> dict:
    if len(body.text) > settings.max_document_chars:
        raise HTTPException(
            status_code=413,
            detail=f"text exceeds {settings.max_document_chars} characters",
        )
    document_id = str(uuid.uuid4())
    now = utcnow()
    store = get_store(settings)
    store.create(
        DocumentRecord(
            document_id=document_id,
            status=DocumentStatus.PENDING,
            title=body.title,
            created_at=now,
            updated_at=now,
        )
    )
    payload = {"document_id": document_id, "text": body.text, "title": body.title}

    if settings.state_machine_arn:
        execution_arn = start_execution(payload, settings)
    else:
        execution_arn = f"local:{document_id}"
        background.add_task(run_locally, payload)
    store.update(document_id, execution_arn=execution_arn)
    log("document_submitted", document_id=document_id, chars=len(body.text))
    return {"document_id": document_id, "status": DocumentStatus.PENDING.value, "execution_arn": execution_arn}


@app.get("/documents/{document_id}")
def get_document(document_id: str) -> DocumentRecord:
    record = get_store(settings).get(document_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="document not found")
    return record


handler = Mangum(app, lifespan="off")
