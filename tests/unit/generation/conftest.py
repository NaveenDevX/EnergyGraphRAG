from pathlib import Path

import pytest

from graphRAG.retrieval.base import (
    GraphEdgeRef, GraphNodeRef, GraphPath, QuerySpec, RetrievalResult, RetrievedChunk,
)
PROMPT_ROOT = Path(__file__).resolve().parents[3] / "src" / "config" / "prompts" / "generation"


@pytest.fixture
def prompt_root() -> Path:
    return PROMPT_ROOT


@pytest.fixture
def make_chunk():
    def _make(i=1, **kw):
        base = dict(chunk_id=f"id{i:030d}", text=f"Passage {i} about operations.", ticker="COP",
                    fiscal_year=2025, item="1A", section_path="Risk Factors",
                    sources=["vector"], vector_score=0.8)
        return RetrievedChunk(**{**base, **kw})
    return _make


@pytest.fixture
def make_path():
    def _make(i=1, conf=0.9, evidence=("ConocoPhillips operates in the Permian.",), chunk_ids=("c1",)):
        a = GraphNodeRef(id=f"a{i}", type="Company", name="ConocoPhillips")
        b = GraphNodeRef(id=f"b{i}", type="Basin", name=f"Basin {i}")
        e = GraphEdgeRef(edge_id=f"e{i}", type="OPERATES_IN", source_id=a.id, target_id=b.id,
                         source_name=a.name, target_name=b.name, confidence=conf,
                         evidence=list(evidence), chunk_ids=list(chunk_ids))
        return GraphPath(nodes=[a, b], edges=[e], score=0.5)
    return _make


@pytest.fixture
def make_result():
    def _make(chunks=(), paths=(), intent="lookup", tickers=("COP",), years=(), warnings=(),
              route="BOTH", raw="Which basins does COP operate in?"):
        q = QuerySpec(raw_query=raw, normalized_query=raw, intent=intent, route=route,
                      tickers=list(tickers), fiscal_years=list(years))
        return RetrievalResult(query=q, route=route, chunks=list(chunks), paths=list(paths),
                               warnings=list(warnings))
    return _make