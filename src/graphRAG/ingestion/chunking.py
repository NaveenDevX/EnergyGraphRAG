"""Section-aware, deterministic chunking for SEC 10-K filings."""
from __future__ import annotations

import hashlib
import re

from graphRAG.config import settings_yaml
from graphRAG.ingestion.loaders import SourceDocument
from graphRAG.models.schema import Chunk

_ITEM_RE = re.compile(
    r"^\s*item\s+(\d{1,2}[a-z]?)\b\s*[.)\-:]?\s*(.*?)\s*$",
    re.IGNORECASE,
)
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")


def _sections(
    text: str,
    keep_items: set[str],
    min_chars: int,
) -> list[tuple[str, str, str]]:
    sections: list[tuple[str, str, str]] = []
    active_item: str | None = None
    title = ""
    body: list[str] = []

    def flush() -> None:
        if active_item in keep_items:
            content = "\n".join(body).strip()
            if len(content) >= min_chars:
                section_path = (
                    f"Item {active_item} — {title}" if title else f"Item {active_item}"
                )
                sections.append((active_item, section_path, content))

    for line in text.splitlines():
        match = _ITEM_RE.match(line)
        if match:
            flush()
            active_item = match.group(1).upper()
            title = match.group(2).strip(" .:-")
            body = []
        elif active_item in keep_items:
            body.append(line)

    flush()
    return sections


def _split(text: str, target: int, overlap: int) -> list[str]:
    normalized = _MULTI_NEWLINES_RE.sub("\n\n", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(start + target, length)
        if end < length:
            min_cut = start + target // 2
            boundary = normalized.rfind("\n\n", min_cut, end)
            if boundary == -1:
                boundary = normalized.rfind("\n", min_cut, end)
            if boundary == -1:
                boundary = normalized.rfind(" ", min_cut, end)
            if boundary > start:
                end = boundary

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = end - overlap
        start = max(start + 1, next_start)

    return chunks


def chunk_document(document: SourceDocument) -> list[Chunk]:
    cfg = settings_yaml().get("chunking", {})
    keep_items = {
        str(item).upper()
        for item in cfg.get("keep_items", ["1", "1A", "2", "7", "8"])
    }
    target = int(cfg.get("target_chars", 3200))
    overlap = int(cfg.get("overlap_chars", 400))
    min_chars = int(cfg.get("min_chars", 500))

    if target < 1 or overlap < 0 or overlap >= target:
        raise ValueError(
            "chunking.target_chars must be positive and "
            "overlap_chars must be in [0, target_chars)"
        )

    sections = _sections(document.text, keep_items, min_chars)
    if not sections:
        raise ValueError(
            f"No configured 10-K items {sorted(keep_items)} found in {document.doc_id}"
        )

    chunks: list[Chunk] = []
    index = 0

    for item, section_path, body in sections:
        for piece in _split(body, target, overlap):
            chunk_hash = hashlib.sha256(piece.encode("utf-8")).hexdigest()
            stable_key = (
                f"{document.doc_id}\0{item}\0{section_path}\0{index}\0{chunk_hash}"
            )
            chunk_id = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:32]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    ticker=document.ticker,
                    fiscal_year=document.fiscal_year,
                    item=item,
                    section_path=section_path,
                    idx=index,
                    text=piece,
                    chunk_hash=chunk_hash,
                    source_url=document.source_url,
                    document_hash=document.document_hash,
                )
            )
            index += 1

    return chunks