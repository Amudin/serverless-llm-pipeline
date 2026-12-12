# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

import pytest

from pipeline.chunking import chunk_text


def test_short_text_is_one_chunk():
    chunks = chunk_text("Hello world.", size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."


def test_long_text_is_split_with_overlap_and_full_coverage():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start < prev.end
    assert chunks[0].start == 0 and chunks[-1].end == len(text)


def test_prefers_sentence_boundaries():
    text = ("A" * 150 + ". ") + ("B" * 150 + ". ")
    chunks = chunk_text(text, size=200, overlap=0)
    assert chunks[0].text.endswith(".")


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_rejects_bad_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size=size, overlap=overlap)
