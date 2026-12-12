import re

import pytest

from graphRAG.retrieval.base import (
    GraphEdgeRef, GraphNodeRef, GraphPath, QuerySpec, RetrievalResult, RetrievedChunk,
)
from graphRAG.retrieval.context_builder import ContextBuilder
from graphRAG.retrieval.query_processor import QueryProcessor

LABEL = re.compile(r"\[([EP]\d+)\]")


def chunk(i: int, n: int = 900, **kw) -> RetrievedChunk:
    base = dict(chunk_id=f"deadbeef{i:024d}", text=(f"Passage {i}. " + "word " * n)[:n],
                ticker="COP", fiscal_year=2025, item="1A", section_path="Risk Factors",
                sources=["vector"])
    return RetrievedChunk(**{**base, **kw})


def path(i: int, conf: float = 0.9) -> GraphPath:
    a, b = GraphNodeRef(id=f"a{i}", type="Company", name="ConocoPhillips"), \
           GraphNodeRef(id=f"b{i}", type="Basin", name=f"Basin {i}")
    e = GraphEdgeRef(edge_id=f"e{i}", type="OPERATES_IN", source_id=a.id, target_id=b.id,
                     source_name=a.name, target_name=b.name, confidence=conf,
                     evidence=[f"ConocoPhillips operates in Basin {i}."],
                     chunk_ids=[f"deadbeef{i:024d}"])
    return GraphPath(nodes=[a, b], edges=[e], score=1.0 - i / 100)


def result(n_chunks=5, n_paths=4, **kw) -> RetrievalResult:
    q = QuerySpec(raw_query="Which basins does COP operate in?",
                  normalized_query="Which basins does COP operate in?", route="BOTH")
    return RetrievalResult(query=q, route="BOTH",
                           chunks=[chunk(i) for i in range(n_chunks)],
                           paths=[path(i) for i in range(n_paths)], **kw)


cb = ContextBuilder()


@pytest.mark.parametrize("tokens", [60, 150, 400, 900, 2000, 6000])
def test_never_exceeds_budget(tokens):
    ctx = cb.build_labeled(result(), token_budget=tokens)
    assert len(ctx.text) <= tokens * cb.chars_per_token


@pytest.mark.parametrize("tokens", [150, 400, 900, 2000])
def test_label_round_trip(tokens):
    ctx = cb.build_labeled(result(), token_budget=tokens)
    in_text = set(LABEL.findall(ctx.text))
    assert in_text == ctx.evidence.labels()          # nothing missing either way
    assert ctx.evidence.labels()                     # not vacuous


def test_labels_are_sequential_after_truncation():
    ctx = cb.build_labeled(result(n_chunks=8), token_budget=500)
    e = sorted(ctx.evidence.chunks, key=lambda s: int(s[1:]))
    assert e == [f"E{i}" for i in range(1, len(e) + 1)]
    assert ctx.omitted_chunks == 8 - len(e) or ctx.evidence.chunks[e[-1]].truncated


def test_raw_chunk_ids_never_in_prompt_text():
    ctx = cb.build_labeled(result(), token_budget=2000)
    assert "deadbeef" not in ctx.text
    assert all(c.chunk_id.startswith("deadbeef") for c in ctx.evidence.chunks.values())


def test_paths_cannot_starve_chunks():
    ctx = cb.build_labeled(result(n_chunks=5, n_paths=30), token_budget=1200)
    assert ctx.evidence.chunks, "chunks must survive a path flood"
    assert ctx.omitted_paths > 0


def test_paths_use_full_budget_when_no_chunks():
    r = result(n_chunks=0, n_paths=30)
    ctx = cb.build_labeled(r, token_budget=1200)
    capped = cb.build_labeled(result(n_chunks=5, n_paths=30), token_budget=1200)
    assert len(ctx.evidence.paths) > len(capped.evidence.paths)


def test_path_entry_carries_evidence_and_supporting_chunks():
    ctx = cb.build_labeled(result(n_paths=1), token_budget=3000)
    p = ctx.evidence.paths["P1"]
    assert p.quotes and "operates in Basin 0" in p.quotes[0]
    assert p.chunk_ids == (f"deadbeef{0:024d}",)
    assert p.confidence == pytest.approx(0.9)
    assert "Confidence: 0.90" in ctx.text


def test_empty_result_gives_empty_map():
    r = RetrievalResult(query=result().query, route="VECTOR")
    ctx = cb.build_labeled(r, token_budget=500)
    assert ctx.text == "" and ctx.evidence.is_empty()


def test_evidence_map_is_immutable():
    ctx = cb.build_labeled(result(), token_budget=2000)
    with pytest.raises(Exception):
        ctx.evidence.chunks["E1"].label = "E9"
    with pytest.raises(Exception):
        ctx.text = "tampered"


def test_unknown_label_lookup_is_none():
    ctx = cb.build_labeled(result(), token_budget=2000)
    assert ctx.evidence.get("E999") is None
    assert ctx.evidence.get("deadbeef" + "0" * 24) is None


def test_legacy_build_unchanged_contract():
    out = cb.build(result(), token_budget=1500)
    assert out.startswith("Question: ") and "Source [deadbeef" in out and "Graph path 1:" in out


def test_vector_score_survives_model_and_warnings_default():
    c = chunk(1, vector_score=0.83)
    assert c.vector_score == 0.83 and result().warnings == []

def test_company_name_resolves_to_ticker_and_item_is_not_a_mention():
    cfg = {"universe": [{"name": "ConocoPhillips", "ticker": "COP", "aliases": []}]}
    qp = QueryProcessor(cfg, {"seeds": {}})
    assert qp.process("Which basins does ConocoPhillips operate in?").tickers == ["COP"]
    assert "Item" not in qp.process("What risks are in Item 1A for COP?").entity_mentions