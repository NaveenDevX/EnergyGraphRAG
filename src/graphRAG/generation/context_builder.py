from __future__ import annotations

from graphRAG.retrieval.base import GraphPath, RetrievalResult
from graphRAG.retrieval.evidence import EvidenceMap, LabeledContext


def _format_path(path: GraphPath) -> str:
    hops: list[str] = []
    for idx, edge in enumerate(path.edges):
        src = edge.source_name or path.nodes[idx].name
        dst = edge.target_name or path.nodes[idx + 1].name
        conf = f" (conf={edge.confidence:.2f})" if edge.confidence is not None else ""
        detail = f": {edge.detail}" if edge.detail else ""
        hops.append(f"{src} -[{edge.type}{conf}]-> {dst}{detail}")
    chain = " ; ".join(hops)
    ev_ids = ", ".join(path.evidence_chunk_ids)
    return f"{chain} [chunks: {ev_ids}]" if ev_ids else chain


def build_context(result: RetrievalResult) -> LabeledContext:
    evidence = EvidenceMap()
    blocks: list[str] = []

    for i, chunk in enumerate(result.chunks, start=1):
        label = f"E{i}"
        evidence.chunks[label] = chunk
        meta = " | ".join(
            part
            for part in (
                chunk.ticker,
                f"FY{chunk.fiscal_year}" if chunk.fiscal_year is not None else None,
                f"Item {chunk.item}" if chunk.item else None,
                chunk.section_path,
            )
            if part
        )
        header = f"[{label}] ({meta})" if meta else f"[{label}]"
        blocks.append(f"{header}\n{chunk.text.strip()}")

    for i, path in enumerate(result.paths, start=1):
        label = f"P{i}"
        evidence.paths[label] = path
        blocks.append(f"[{label}] {_format_path(path)}")

    return LabeledContext(text="\n\n".join(blocks), evidence=evidence)