# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

"""Run the pipeline locally on a text file.

python -m pipeline.cli examples/quarterly_update.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .models import DocumentRecord, DocumentStatus
from .orchestrator import run_locally
from .store import get_store, utcnow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="text file to analyse")
    parser.add_argument("--history", action="store_true", help="print the state transition history")
    args = parser.parse_args(argv)

    text = args.path.read_text(encoding="utf-8")
    document_id = str(uuid.uuid4())
    now = utcnow()
    store = get_store()
    store.create(
        DocumentRecord(
            document_id=document_id, status=DocumentStatus.PENDING, title=args.path.stem, created_at=now, updated_at=now
        )
    )

    result = run_locally({"document_id": document_id, "text": text, "title": args.path.stem})
    if args.history:
        for event in result.history:
            print(json.dumps(event), file=sys.stderr)

    record = store.get(document_id)
    print(
        json.dumps({"execution": result.status, "record": record.model_dump(mode="json") if record else None}, indent=2)
    )
    return 0 if result.status == "SUCCEEDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
