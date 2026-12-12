# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import io
import json
import urllib.error

import boto3
import pytest
from botocore.stub import Stubber

from pipeline.config import Settings
from pipeline.errors import LLMError, LLMOutputError, LLMRateLimitError, LLMTransientError
from pipeline.llm import LLMRequest, MockLLM, anthropic_http, get_llm, parse_json_output
from pipeline.llm.bedrock import BedrockLLM
from pipeline.models import Extraction

REQ = LLMRequest(task="summarize_chunk", system="sys", prompt="<document>Hello there. General Kenobi.</document>")


def test_parse_json_output_tolerates_fences_and_prose():
    text = 'Here you go:\n```json\n{"title": "T", "confidence": 0.5}\n```'
    assert parse_json_output(text, Extraction).title == "T"


@pytest.mark.parametrize("text", ["no json here", '{"title": "T"', '{"title": "T", "confidence": 7}'])
def test_parse_json_output_raises_llm_output_error(text):
    with pytest.raises(LLMOutputError):
        parse_json_output(text, Extraction)


def test_mock_is_deterministic_and_reports_usage():
    a, b = MockLLM().complete(REQ), MockLLM().complete(REQ)
    assert a.text == b.text and a.input_tokens > 0 and a.provider == "mock"


def test_factory():
    assert get_llm(Settings(llm_provider="mock")).name == "mock"
    with pytest.raises(ValueError):
        get_llm(Settings(llm_provider="nope"))
    with pytest.raises(ValueError):
        get_llm(Settings(llm_provider="bedrock", llm_model=None))


@pytest.fixture
def bedrock(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    client = boto3.client("bedrock-runtime", aws_access_key_id="x", aws_secret_access_key="x")
    with Stubber(client) as stub:
        yield BedrockLLM("example-model-id", client=client), stub


def test_bedrock_success(bedrock):
    llm, stub = bedrock
    stub.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "A summary."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 3, "totalTokens": 15},
            "metrics": {"latencyMs": 10},
        },
    )
    resp = llm.complete(REQ)
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("A summary.", 12, 3)


@pytest.mark.parametrize(
    "code,error",
    [
        ("ThrottlingException", LLMRateLimitError),
        ("ServiceUnavailableException", LLMTransientError),
        ("ValidationException", LLMError),
    ],
)
def test_bedrock_error_mapping(bedrock, code, error):
    llm, stub = bedrock
    stub.add_client_error("converse", service_error_code=code, http_status_code=400)
    with pytest.raises(error) as info:
        llm.complete(REQ)
    if error is LLMError:
        assert type(info.value) is LLMError


def _http_error(code):
    return urllib.error.HTTPError(anthropic_http.API_URL, code, "err", {}, io.BytesIO(b"{}"))


@pytest.mark.parametrize("code,error", [(429, LLMRateLimitError), (529, LLMTransientError), (400, LLMError)])
def test_anthropic_error_mapping(monkeypatch, code, error):
    def fake_urlopen(req, timeout):
        raise _http_error(code)

    monkeypatch.setattr(anthropic_http.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(error):
        anthropic_http.AnthropicLLM("example-model-id", api_key="test").complete(REQ)


def test_anthropic_success(monkeypatch):
    captured = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        captured["body"] = json.loads(req.data)
        captured["headers"] = dict(req.header_items())
        return Resp(
            json.dumps(
                {"content": [{"type": "text", "text": "Hi"}], "usage": {"input_tokens": 5, "output_tokens": 1}}
            ).encode()
        )

    monkeypatch.setattr(anthropic_http.urllib.request, "urlopen", fake_urlopen)
    resp = anthropic_http.AnthropicLLM("example-model-id", api_key="test").complete(REQ)
    assert resp.text == "Hi" and resp.input_tokens == 5
    assert captured["body"]["model"] == "example-model-id"
    assert captured["headers"]["X-api-key"] == "test"


def test_anthropic_requires_key():
    with pytest.raises(ValueError):
        anthropic_http.AnthropicLLM("example-model-id")
