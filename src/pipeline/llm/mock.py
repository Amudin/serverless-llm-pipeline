# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

"""Deterministic offline model for local runs and tests. Uses simple heuristics,
no network."""

from __future__ import annotations

import json
import re
from collections import Counter

from ..errors import LLMTransientError
from .base import LLMRequest, LLMResponse

_STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from had has have he her his
    i if in into is it its may me more most must my no not of on or our out over she should so
    some such than that the their them then there these they this those to up us was we were
    what when where which while who will with would you your also about after all any each only
    other very just need needs please""".split()
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MONEY = re.compile(r"(?:\$|USD\s?|EUR\s?|€|£)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|million|thousand))?", re.I)
_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2}(?:, \d{4})?\b"
)
_PROPER = re.compile(r"\b[A-Z][a-z]+(?:[ \t]+(?:[A-Z][a-z]+|(?:Inc|LLC|Ltd|Corp)\b\.?))+")
_ORG_SUFFIX = ("Inc", "LLC", "Ltd", "Corp", "Group", "University", "Bank", "Labs", "Foundation")
_ACTION = re.compile(r"\b(must|should|need to|needs to|will|please|action:|todo)\b", re.I)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class MockLLM:
    name = "mock"

    def __init__(self, fail_first: int = 0, malformed_first: int = 0) -> None:
        self._fail_remaining = fail_first
        self._malformed_remaining = malformed_first
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise LLMTransientError("mock: injected transient failure")

        body = _extract_input(request.prompt)
        if request.task == "extract_entities":
            if self._malformed_remaining > 0:
                self._malformed_remaining -= 1
                text = '{"title": "unterminated'
            else:
                text = json.dumps(self._extract(body))
        else:
            text = self._summarize(body)
        return LLMResponse(
            text=text,
            input_tokens=_approx_tokens(request.system + request.prompt),
            output_tokens=_approx_tokens(text),
            provider=self.name,
        )

    @staticmethod
    def _summarize(text: str, max_sentences: int = 2) -> str:
        sentences = _sentences(text)
        if not sentences:
            return ""
        first, rest = sentences[0], sentences[1:]
        picked = [first]
        if rest and max_sentences > 1:
            picked.append(max(rest, key=lambda s: len(set(s.lower().split()) - _STOPWORDS)))
        return " ".join(picked)[:600]

    @staticmethod
    def _extract(text: str) -> dict:
        entities: list[dict] = []
        seen: set[tuple[str, str]] = set()

        def add(kind: str, value: str) -> None:
            key = (kind, value.strip())
            if key[1] and key not in seen:
                seen.add(key)
                entities.append({"type": kind, "value": key[1]})

        for m in _EMAIL.findall(text):
            add("email", m)
        for m in _MONEY.findall(text):
            add("money", m)
        for m in _DATE.findall(text):
            add("date", m)
        for m in _PROPER.findall(text):
            if _DATE.fullmatch(m):
                continue
            kind = "organization" if m.split()[-1].rstrip(".") in _ORG_SUFFIX else "person"
            add(kind, m)

        words = [w for w in re.findall(r"[a-z][a-z-]{3,}", text.lower()) if w not in _STOPWORDS]
        topics = [w for w, _ in Counter(words).most_common(5)]
        actions = [s for s in _sentences(text) if _ACTION.search(s)][:5]
        sentences = _sentences(text)
        title = (sentences[0] if sentences else "Untitled")[:80].rstrip(".")
        confidence = 0.3 if not entities else min(0.95, 0.55 + 0.05 * len(entities))
        return {
            "title": title,
            "topics": topics,
            "entities": entities[:25],
            "action_items": actions,
            "confidence": round(confidence, 2),
        }


def _extract_input(prompt: str) -> str:
    match = re.search(r"<document>\s*(.*?)\s*</document>", prompt, re.S)
    return match.group(1) if match else prompt
