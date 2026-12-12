# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Amudin Numeri

from __future__ import annotations

from .models import Chunk


def chunk_text(text: str, size: int = 2000, overlap: int = 200) -> list[Chunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = text.strip()
    chunks: list[Chunk] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            end = _best_break(text, start, end)
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(index=len(chunks), text=piece, start=start, end=end))
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _best_break(text: str, start: int, end: int) -> int:
    floor = start + (end - start) // 2
    for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = text.rfind(sep, floor, end)
        if pos != -1:
            return pos + len(sep)
    return end
