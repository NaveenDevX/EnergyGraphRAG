"""Turn raw model output into clean text plus validated citations.

Contract 2: only labels present in this request's EvidenceMap are accepted. Anything else
([E99], a raw chunk id, a malformed group) is stripped from the text and reported."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from graphRAG.generation.models import Citation
from graphRAG.retrieval.evidence import EvidenceMap

_BRACKET = re.compile(r"(\s*)\[([^\[\]\n]{1,80})\]")
_LABEL_TOKEN = re.compile(r"[EP]\d+", re.IGNORECASE)
_LABEL_START = re.compile(r"[EP]\d+\b", re.IGNORECASE)
_RAW_ID = re.compile(r"[0-9a-fA-F]{16,}")
_SPLIT = re.compile(r"[,;\s]+|\band\b", re.IGNORECASE)
_ADJACENT_DUP = re.compile(r"(\[[EP]\d+\])(?:\s*\1)+")
MARKER = re.compile(r"\[([EP]\d+)\]")


class ParsedAnswer(BaseModel):
    text: str                                            # normalized: valid labels only, as [E1][P2]
    citations: list[Citation] = Field(default_factory=list)   # unique, in order of first appearance
    invalid_labels: list[str] = Field(default_factory=list)   # e.g. ["E99", "raw_id", "malformed"]
    mention_count: int = 0                               # valid markers left in the text


def _expand(label: str, evidence: EvidenceMap) -> Citation:
    chunk = evidence.chunks.get(label)
    if chunk is not None:
        return Citation(
            label=label, kind="chunk", chunk_ids=(chunk.chunk_id,), ticker=chunk.ticker,
            fiscal_year=chunk.fiscal_year, item=chunk.item, section_path=chunk.section_path,
            source_url=chunk.source_url,
        )
    path = evidence.paths[label]
    return Citation(
        label=label, kind="path", chunk_ids=path.chunk_ids, relation_text=path.relation_text,
        quotes=path.quotes, confidence=path.confidence,
    )


def parse_citations(text: str, evidence: EvidenceMap) -> ParsedAnswer:
    valid = evidence.labels()
    invalid: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        lead, content = match.group(1), match.group(2).strip()
        tokens = [t for t in _SPLIT.split(content) if t]
        if tokens and all(_LABEL_TOKEN.fullmatch(t) for t in tokens):
            keep: list[str] = []
            for token in dict.fromkeys(t.upper() for t in tokens):
                if token in valid:
                    keep.append(token)
                else:
                    invalid.append(token)
            return lead + "".join(f"[{label}]" for label in keep) if keep else ""
        if _RAW_ID.fullmatch(content):
            invalid.append("raw_id")
            return ""
        if _LABEL_START.match(content):
            invalid.append("malformed")                  # e.g. "[E1-E3]", "[E1 and Item 1A]"
            return ""
        return match.group(0)                            # "[sic]", "[1]", "[Item 1A]": not ours

    cleaned = _BRACKET.sub(_sub, text or "")
    cleaned = _ADJACENT_DUP.sub(r"\1", cleaned).strip()
    labels = list(dict.fromkeys(MARKER.findall(cleaned)))
    return ParsedAnswer(
        text=cleaned,
        citations=[_expand(label, evidence) for label in labels],
        invalid_labels=list(dict.fromkeys(invalid)),
        mention_count=len(MARKER.findall(cleaned)),
    )