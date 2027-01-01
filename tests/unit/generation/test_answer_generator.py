from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from graphRAG.generation.answer_generator import AnswerGenerator
from graphRAG.generation.answer_validator import AnswerValidator, ValidatorConfig
from graphRAG.generation.evidence_gate import EvidenceGate, GateConfig
from graphRAG.generation.llm_client import (
    ClientEvent,
    LLMClient,
    LLMClientConfig,
    PermanentLLMError,
    ProviderResult,
    StreamPiece,
)
from graphRAG.generation.models import Attempt, Message, Usage
from graphRAG.generation.prompt_manager import PromptManager
from graphRAG.retrieval.base import (
    GraphEdgeRef,
    GraphNodeRef,
    GraphPath,
    QueryRoute,
    QuerySpec,
    RetrievalResult,
    RetrievedChunk,
)
from graphRAG.retrieval.evidence import EvidenceMap, LabeledContext


class _FakeClock:
    def __init__(self, step: float = 0.01) -> None:
        self.now = 100.0
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class _ScriptedProvider:
    def __init__(
        self,
        name: str,
        *,
        complete_results: list[ProviderResult | Exception] | None = None,
        stream_batches: list[list[StreamPiece | Exception]] | None = None,
    ) -> None:
        self.name = name
        self.complete_calls = 0
        self.stream_calls = 0
        self._complete_results = list(complete_results or [])
        self._stream_batches = list(stream_batches or [])

    def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> ProviderResult:
        self.complete_calls += 1
        item = self._complete_results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(
        self,
        messages: list[Message],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ):
        self.stream_calls += 1
        batch = self._stream_batches.pop(0)
        for item in batch:
            if isinstance(item, Exception):
                raise item
            yield item


def _prompts_root() -> Path:
    root = Path(__file__).resolve().parents[3] / "src" / "config" / "prompts"
    if (root / "v1").is_dir():
        return root
    pytest.skip("Prompt templates not found at src/config/prompts/v1")


def _make_chunk(chunk_id: str = "chk_1", ticker: str = "XOM", year: int = 2024) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{ticker} FY{year} capital expenditures were $12.4 billion.",
        ticker=ticker,
        fiscal_year=year,
        item="7",
        section_path="MD&A > Liquidity and Capital Resources",
        source_url="https://example.com/sec/filing",
        sources=["vector"],
        vector_score=0.91,
    )


def _make_path(chunk_id: str = "chk_1") -> GraphPath:
    nodes = [
        GraphNodeRef(id="n_xom", type="Company", name="XOM"),
        GraphNodeRef(id="n_permian", type="Basin", name="Permian Basin"),
    ]
    edges = [
        GraphEdgeRef(
            edge_id="e_1",
            type="OPERATES_IN",
            source_id="n_xom",
            target_id="n_permian",
            source_name="XOM",
            target_name="Permian Basin",
            confidence=0.92,
            evidence=[chunk_id],
            chunk_ids=[chunk_id],
        )
    ]
    return GraphPath(nodes=nodes, edges=edges, evidence_chunk_ids=[chunk_id], score=0.92)


def _make_result(
    *,
    intent: str = "lookup",
    route: QueryRoute = "BOTH",
    tickers: list[str] | None = None,
    fiscal_years: list[int] | None = None,
    chunks: list[RetrievedChunk] | None = None,
    paths: list[GraphPath] | None = None,
    warnings: list[str] | None = None,
) -> RetrievalResult:
    spec = QuerySpec(
        raw_query="What was XOM CapEx in FY2024?",
        normalized_query="xom capex fy2024",
        intent=intent,  # type: ignore[arg-type]
        route=route,
        tickers=tickers if tickers is not None else ["XOM"],
        fiscal_years=fiscal_years if fiscal_years is not None else [2024],
    )
    return RetrievalResult(
        query=spec,
        route=route,
        chunks=chunks if chunks is not None else [_make_chunk()],
        paths=paths if paths is not None else [],
        warnings=warnings or [],
    )


def _build_context(result: RetrievalResult) -> LabeledContext:
    evidence = EvidenceMap()
    lines: list[str] = []
    for idx, chunk in enumerate(result.chunks, start=1):
        label = f"E{idx}"
        evidence.chunks[label] = chunk
        lines.append(f"[{label}] {chunk.text}")
    for idx, path in enumerate(result.paths, start=1):
        label = f"P{idx}"
        evidence.paths[label] = path
        summary = " -> ".join(n.name for n in path.nodes)
        lines.append(f"[{label}] {summary}")
    return LabeledContext(text="\n".join(lines), evidence=evidence)


def _make_generator(
    *,
    provider: _ScriptedProvider | None = None,
    build_context_fn: Any = _build_context,
    gate_config: GateConfig | None = None,
    clock: _FakeClock | None = None,
) -> tuple[AnswerGenerator, _ScriptedProvider]:
    prov = provider or _ScriptedProvider(
        "groq/test-model",
        complete_results=[
            ProviderResult(
                text="XOM CapEx was $12.4 billion in FY2024 [E1, P1].",
                input_tokens=40,
                output_tokens=14,
            )
        ],
        stream_batches=[[
            StreamPiece(text="XOM CapEx was "),
            StreamPiece(text="$12.4 billion [E1].", input_tokens=40, output_tokens=14),
        ]],
    )
    llm = LLMClient(
        [prov],
        LLMClientConfig(max_retries=0, commit_after_chars=0),
        sleep=lambda _: None,
        clock=clock or _FakeClock(),
    )
    generator = AnswerGenerator(
        gate=EvidenceGate(gate_config or GateConfig(min_vector_similarity=0.0)),
        prompts=PromptManager(_prompts_root(), version="v1"),
        llm=llm,
        validator=AnswerValidator(ValidatorConfig(known_tickers=frozenset({"XOM", "CVX"}))),
        build_context=build_context_fn,
        clock=clock or _FakeClock(),
    )
    return generator, prov


def test_generate_happy_path_normalizes_citations_and_versions() -> None:
    result = _make_result(paths=[_make_path()])

    def _ctx(res: RetrievalResult) -> LabeledContext:
        ev = EvidenceMap()
        ev.chunks["E1"] = res.chunks[0]
        ev.paths["P1"] = res.paths[0]
        return LabeledContext(text="[E1] chunk\n[P1] path", evidence=ev)

    gen, prov = _make_generator(build_context_fn=_ctx)
    answer = gen.generate(result)

    assert prov.complete