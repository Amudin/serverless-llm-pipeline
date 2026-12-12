# serverless-llm-pipeline

[![CI](https://github.com/Amudin/serverless-llm-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Amudin/serverless-llm-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A document processing pipeline on AWS Lambda and Step Functions. You submit text to a FastAPI endpoint; the pipeline splits it into chunks, summarizes the chunks in parallel with an LLM, merges the summaries, and extracts structured JSON (title, topics, people, organizations, dates, amounts, action items, confidence). Low-confidence results are marked for review. Results are stored in DynamoDB and read back over the API.

LLM providers: Amazon Bedrock, Anthropic, or a deterministic offline mock used for local runs and tests.

## Architecture

```mermaid
flowchart LR
    Client -->|POST /documents| API[API Gateway]
    API --> ApiFn[Lambda: FastAPI]
    ApiFn --> DDB[(DynamoDB)]
    ApiFn -->|StartExecution| SFN

    subgraph SFN[Step Functions]
        V[ValidateAndChunk] --> M[Map: SummarizeChunk]
        M --> R[ReduceSummaries]
        R --> E[ExtractEntities]
        E --> Q{confidence < 0.5}
        Q -->|yes| NR[NEEDS_REVIEW]
        Q -->|no| OK[COMPLETED]
        NR --> P[PersistResult]
        OK --> P
    end

    P --> DDB
    Client -->|GET /documents/id| ApiFn
```

- `statemachine/pipeline.asl.json`: the state machine. LLM steps retry with backoff on throttling and transient errors, extraction retries on invalid JSON, and every step has a catch that records the failure on the document.
- `src/pipeline/steps/`: one Lambda handler per state.
- `src/pipeline/llm/`: provider interface and the Bedrock, Anthropic and mock clients. Provider errors map to exception classes whose names the state machine's retry rules match.
- `src/pipeline/api/app.py`: FastAPI app, served on Lambda through Mangum.
- `src/pipeline/local_sfn.py`: a small interpreter for the parts of Amazon States Language this project uses, so the deployed state machine definition also runs locally and in tests.
- `template.yaml`: AWS SAM template for the Lambdas, state machine, DynamoDB table, HTTP API and IAM policies.

Documents are limited to 100,000 characters because Step Functions payloads are capped at 256 KB. Larger inputs would go to S3 with only the key passed through the state machine.

## Quick start

Requires Python 3.11+. No AWS account or API key is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m pipeline.cli examples/quarterly_update.txt
python -m pipeline.cli examples/vague_note.txt --history

uvicorn pipeline.api.app:app --app-dir src --reload
curl -s -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"title": "Update", "text": "Northwind Labs hired Priya Raman on 2026-10-03."}'
curl -s localhost:8000/documents/<document_id>
```

To use a real model, copy `.env.example` to `.env` and set `LLM_PROVIDER`, `LLM_MODEL` and, for Anthropic, `ANTHROPIC_API_KEY`.

## Tests

```bash
pytest -q
ruff check src tests
cfn-lint template.yaml
```

The tests cover the state machine end to end (success, review routing, parallel fan-out, retries, recorded failures), the API, the DynamoDB store (with moto), provider error handling, and consistency between the state machine, the handlers and the SAM template.

## Deploying

With the AWS SAM CLI and an AWS account:

```bash
sam build
sam deploy --guided
```

Template parameters: `LlmProvider` (`mock`, `bedrock` or `anthropic`), `LlmModel`, and `AnthropicApiKeySecretArn` for a key kept in Secrets Manager.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, Copyright (c) 2026 Amudin Numeri. See [LICENSE](LICENSE).
