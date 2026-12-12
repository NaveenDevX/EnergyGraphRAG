"""Build citation-preserving evidence context within a simple token budget."""

from __future__ import annotations

from graphRAG.retrieval.base import GraphPath, RetrievalResult
from graphRAG.retrieval.evidence import (
    ChunkEvidence,
    EvidenceMap,
    LabeledContext,
    PathEvidence,
)

_SEP = "\n\n"
_PATH_HEADER = (
    "Extracted relationships (machine-extracted from the filings; "
    "if one conflicts with a source passage, trust the passage):"
)
_CHUNK_HEADER = "Source passages:"
_TRUNC = " … [truncated]"
_MIN_TRUNCATED_BODY = 40


def _format_item(item: str | None) -> str | None:
    if not item:
        return None
    cleaned = item.strip()
    if not cleaned:
        return None
    if cleaned.casefold().startswith("item "):
        return "Item " + cleaned[5:].strip()
    return f"Item {cleaned}"


def _relation_text(path: GraphPath) -> str:
    parts = []
    for i, edge in enumerate(path.edges):
        left, right = path.nodes[i], path.nodes[i + 1]
        edge_label = f"{edge.type}: {edge.detail}" if edge.detail else edge.type
        if edge.traversed_forward:
            parts.append(f"{left.name} -[{edge_label}]-> {right.name}")
        else:
            parts.append(f"{right.name} -[{edge_label}]-> {left.name}")
    return " ; ".join(parts)


class ContextBuilder:
    """Format retrieved evidence; token budget uses a conservative char estimate."""

    def __init__(self, *, chars_per_token: int = 4, max_evidence_per_path: int = 3) -> None:
        if chars_per_token < 1:
            raise ValueError("chars_per_token must be positive")
        if max_evidence_per_path < 0:
            raise ValueError("max_evidence_per_path must be a non-negative integer")
        self.chars_per_token = chars_per_token
        self.max_evidence_per_path = max_evidence_per_path

    # ------------------------------------------------------------------ labeled (generation)
    def build_labeled(
        self,
        result: RetrievalResult,
        *,
        token_budget: int = 4000,
        path_budget_fraction: float = 0.4,
    ) -> LabeledContext:
        """Label evidence [P#]/[E#] AFTER budgeting, so every label in the text is in the map
        and every map entry is in the text. Raw chunk ids never reach the prompt. The question
        is not included; the prompt manager places it. Total length never exceeds the budget.

        Paths are capped at `path_budget_fraction` of the budget when chunks exist, so graph
        paths cannot starve the source passages that the answer must be grounded in."""
        if token_budget < 1:
            raise ValueError("token_budget must be positive")
        if not 0 < path_budget_fraction <= 1:
            raise ValueError("path_budget_fraction must be in (0, 1]")

        total = token_budget * self.chars_per_token
        parts: list[str] = []
        path_entries: dict[str, PathEvidence] = {}
        chunk_entries: dict[str, ChunkEvidence] = {}

        def used() -> int:
            return len(_SEP.join(parts))

        # paths (first; capped)
        path_limit = total if not result.chunks else int(total * path_budget_fraction)
        for path in result.paths:
            label = f"P{len(path_entries) + 1}"
            block, entry = self._render_path(label, path)
            extra = len(block) + (len(_SEP) + len(_PATH_HEADER) if not path_entries else len(_SEP))
            if used() + extra > path_limit:
                break
            if not path_entries:
                parts.append(_PATH_HEADER)
            parts.append(block)
            path_entries[label] = entry

        # chunks (fill the remainder; truncate the last one if needed)
        for chunk in result.chunks:
            label = f"E{len(chunk_entries) + 1}"
            header = self._chunk_header(label, chunk)
            text = chunk.text.strip()
            block = f"{header}\n{text}"
            prefix = 0 if chunk_entries else len(_CHUNK_HEADER) + len(_SEP)
            base = used() + (len(_SEP) if parts else 0) + prefix
            truncated = False
            if base + len(block) > total:
                room = total - base - len(header) - 1 - len(_TRUNC)
                if room < _MIN_TRUNCATED_BODY:
                    break
                block = f"{header}\n{text[:room].rstrip()}{_TRUNC}"
                truncated = True
            if not chunk_entries:
                parts.append(_CHUNK_HEADER)
            parts.append(block)
            chunk_entries[label] = ChunkEvidence(
                label=label, chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, ticker=chunk.ticker,
                fiscal_year=chunk.fiscal_year, item=chunk.item, section_path=chunk.section_path,
                source_url=chunk.source_url, sources=tuple(chunk.sources), truncated=truncated,
            )
            if truncated:
                break

        return LabeledContext(
            text=_SEP.join(parts),
            evidence=EvidenceMap(chunks=chunk_entries, paths=path_entries),
            omitted_chunks=len(result.chunks) - len(chunk_entries),
            omitted_paths=len(result.paths) - len(path_entries),
        )

    def _render_path(self, label: str, path: GraphPath) -> tuple[str, PathEvidence]:
        relation = _relation_text(path)
        names = tuple(f"{node.name} ({node.type})" for node in path.nodes)
        quotes: tuple[str, ...] = ()
        if self.max_evidence_per_path > 0:
            quotes = tuple(
                dict.fromkeys(
                    q.strip() for edge in path.edges for q in edge.evidence if q and q.strip()
                )
            )[: self.max_evidence_per_path]
        confidence = min((edge.confidence for edge in path.edges), default=0.0)
        lines = [f"[{label}] {relation}", f"Entities: {', '.join(names)}"]
        if quotes:
            lines.append("Evidence: " + " | ".join(f'"{q}"' for q in quotes))
        lines.append(f"Confidence: {confidence:.2f}")
        entry = PathEvidence(
            label=label, relation_text=relation, node_names=names, quotes=quotes,
            confidence=confidence, chunk_ids=tuple(path.evidence_chunk_ids),
        )
        return "\n".join(lines), entry

    @staticmethod
    def _chunk_header(label: str, chunk) -> str:
        metadata = ", ".join(
            value
            for value in (
                chunk.ticker,
                f"FY{chunk.fiscal_year}" if chunk.fiscal_year is not None else None,
                _format_item(chunk.item),
                chunk.section_path,
            )
            if value
        )
        return f"[{label}] ({metadata})" if metadata else f"[{label}]"

    # ------------------------------------------------------------------ legacy (unchanged)
    def build(self, result: RetrievalResult, *, token_budget: int = 4000) -> str:
        if token_budget < 1:
            raise ValueError("token_budget must be positive")
        remaining = token_budget * self.chars_per_token
        sections = [f"Question: {result.query.raw_query}", "Evidence:"]
        remaining -= sum(len(section) + 1 for section in sections)

        for index, path in enumerate(result.paths, start=1):
            node_names = [f"{node.name} ({node.type})" for node in path.nodes]
            relation_parts = []
            for i, edge in enumerate(path.edges):
                left, right = path.nodes[i], path.nodes[i + 1]
                edge_label = f"{edge.type}: {edge.detail}" if edge.detail else edge.type
                if edge.traversed_forward:
                    relation_parts.append(f"{left.name} -[{edge_label}]-> {right.name}")
                else:
                    relation_parts.append(f"{right.name} -[{edge_label}]-> {left.name}")
            relation_text = " ; ".join(relation_parts)
            citations = ", ".join(f"[{chunk_id}]" for chunk_id in path.evidence_chunk_ids)
            evidence_quotes = list(
                dict.fromkeys(
                    quote.strip()
                    for edge in path.edges
                    for quote in edge.evidence
                    if quote and quote.strip()
                )
            )[: self.max_evidence_per_path]
            block = (
                f"\nGraph path {index}: {relation_text}\n"
                f"Entities: {', '.join(node_names)}\n"
                f"Path score: {path.score:.4f}; source chunks: {citations or 'none'}"
            )
            if evidence_quotes and self.max_evidence_per_path > 0:
                block += f"\nRelationship evidence: {' | '.join(evidence_quotes)}"
            if len(block) > remaining:
                break
            sections.append(block)
            remaining -= len(block)

        for chunk in result.chunks:
            citation = f"[{chunk.chunk_id}]"
            formatted_item = _format_item(chunk.item)
            metadata = ", ".join(
                value
                for value in (
                    chunk.ticker,
                    str(chunk.fiscal_year) if chunk.fiscal_year is not None else None,
                    formatted_item,
                    chunk.section_path,
                )
                if value
            )
            header = f"\nSource {citation}"
            if metadata:
                header += f" ({metadata})"
            if chunk.doc_id:
                header += f"; document={chunk.doc_id}"
            body = f"\n{chunk.text.strip()}"
            block = header + body
            if len(block) > remaining:
                if remaining <= len(header) + 20:
                    break
                body_budget = remaining - len(header) - 16
                block = header + "\n" + chunk.text.strip()[:body_budget].rstrip() + " … [truncated]"
            sections.append(block)
            remaining -= len(block)
            if remaining <= 0:
                break

        return "\n".join(sections)