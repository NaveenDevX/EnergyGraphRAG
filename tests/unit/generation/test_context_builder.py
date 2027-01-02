from __future__ import annotations

from graphRAG.generation.context_builder import build_context
from graphRAG.retrieval.base import (
    GraphEdgeRef,
    GraphNodeRef,
    GraphPath,
    QuerySpec,
    RetrievalResult,
    RetrievedChunk,
)


def _spec() -> QuerySpec:
    return QuerySpec(
        raw_query="How does XOM connect to Permian Basin?",
        normalized_query="xom permian basin",
        tickers=["XOM"],
        fiscal_years=[2024],
    )


def test_build_context_formats_chunks_and_paths_with_evidence_map() -> None:
    chunk = RetrievedChunk(
        chunk_id="chk_1",
        text="Capital expenditures were $12.4 billion.",
        ticker="XOM",
        fiscal_year=2024,
        item="7",
        section_path="MD&A",
        sources=["vector"],
        vector_score=0.9,
    )
    path = GraphPath(
        nodes=[
            GraphNodeRef(id="n1", type="Company", name="XOM"),
            GraphNodeRef(id="n2", type="Basin", name="Permian Basin"),
        ],
        edges=[
            GraphEdgeRef(
                edge_id="e1",
                type="OPERATES_IN",
                source_id="n1",
                target_id="n2",
                source_name="XOM",
                target_name="Permian Basin",
                confidence=0.95,
                detail="upstream operations",
                chunk_ids=["chk_1"],
            )
        ],
        evidence_chunk_ids=["chk_1"],
        score=0.95,
    )
    result = RetrievalResult(query=_spec(), route="BOTH", chunks=[chunk], paths=[path])

    labeled = build_context(result)

    assert "[E1] (XOM | FY2024 | Item 7 | MD&A)" in labeled.text
    assert "Capital expenditures were $12.4 billion." in labeled.text
    assert "[P1] XOM -[OPERATES_IN (conf=0.95)]-> Permian Basin: upstream operations [chunks: chk_1]" in labeled.text
    assert "E1" in labeled.evidence.chunks
    assert "P1" in labeled.evidence.paths
    assert not labeled.evidence.is_empty()


def test_build_context_empty_result_is_empty() -> None:
    result = RetrievalResult(query=_spec(), route="VECTOR", chunks=[], paths=[])

    labeled = build_context(result)

    assert labeled.text == ""
    assert labeled.evidence.is_empty()