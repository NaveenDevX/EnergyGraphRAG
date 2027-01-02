from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.embeddings.embedder import QwenEmbeddingService
from graphRAG.generation.answer_generator import AnswerGenerator
from graphRAG.generation.answer_validator import AnswerValidator, ValidatorConfig
from graphRAG.generation.evidence_gate import EvidenceGate, GateConfig
from graphRAG.generation.llm_client import LLMClient
from graphRAG.generation.prompt_manager import PromptManager
from graphRAG.generation.providers.factory import build_llm_client
from graphRAG.retrieval.base import QuerySpec, RetrievalResult
from graphRAG.retrieval.context_builder import ContextBuilder
from graphRAG.retrieval.graph_retriever import GraphRetriever
from graphRAG.retrieval.hybrid_retriever import HybridRetriever
from graphRAG.retrieval.query_processor import QueryProcessor
from graphRAG.retrieval.vector_retriever import VectorRetriever


@dataclass(frozen=True)
class SmokeCase:
    name: str
    spec: QuerySpec
    expect_llm_call: bool
    allowed_statuses: tuple[str, ...]
    require_citations: bool = False
    check_stream: bool = False


def _default_cases() -> list[SmokeCase]:
    return [
        SmokeCase(
            name="single_hop_lookup",
            spec=QuerySpec(
                raw_query="What were COP's capital expenditures and MD&A priorities in FY2025?",
                normalized_query="cop capital expenditures mda fy2025",
                tickers=["COP"],
                fiscal_years=[2025],
                item="7",
                intent="lookup",
                route="VECTOR",
                top_k=6,
            ),
            expect_llm_call=True,
            allowed_statuses=("answered", "partial"),
            require_citations=True,
            check_stream=False,
        ),
        SmokeCase(
            name="multi_hop_relational_stream",
            spec=QuerySpec(
                raw_query="How do upstream basins, assets, and operating relationships connect for COP and DVN?",
                normalized_query="cop dvn basins assets relationships",
                tickers=["COP", "DVN"],
                fiscal_years=[2025],
                intent="relational",
                route="BOTH",
                top_k=8,
                max_hops=3,
            ),
            expect_llm_call=True,
            allowed_statuses=("answered", "partial"),
            require_citations=True,
            check_stream=True,
        ),
        SmokeCase(
            name="clarification_no_llm",
            spec=QuerySpec(
                raw_query="Compare capital efficiency across both companies.",
                normalized_query="compare capital efficiency both companies",
                tickers=[],
                fiscal_years=[2025],
                intent="comparison",
                route="BOTH",
                top_k=5,
            ),
            expect_llm_call=False,
            allowed_statuses=("needs_clarification",),
            require_citations=False,
            check_stream=False,
        ),
        SmokeCase(
            name="out_of_scope_abstain_or_clarify",
            spec=QuerySpec(
                raw_query="What is the baking temperature for sourdough bread?",
                normalized_query="baking temperature sourdough bread",
                tickers=[],
                fiscal_years=[],
                intent="lookup",
                route="VECTOR",
                top_k=4,
            ),
            expect_llm_call=False,
            allowed_statuses=("abstained", "needs_clarification"),
            require_citations=False,
            check_stream=False,
        ),
    ]


def _build_retriever() -> tuple[HybridRetriever, Neo4jClient]:
    neo4j_client = (
        Neo4jClient.from_settings()
        if hasattr(Neo4jClient, "from_settings")
        else Neo4jClient()
    )
    embedder = (
        QwenEmbeddingService.from_settings()
        if hasattr(QwenEmbeddingService, "from_settings")
        else QwenEmbeddingService()
    )

    vector_retriever = VectorRetriever(neo4j_client, embedder)
    graph_retriever = GraphRetriever(neo4j_client)
    query_processor = (
        QueryProcessor.from_settings()
        if hasattr(QueryProcessor, "from_settings")
        else QueryProcessor()
    )

    retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        graph_retriever=graph_retriever,
        query_processor=query_processor,
        rrf_k=60,
        fallback_to_vector=True,
    )
    return retriever, neo4j_client


def _build_llm_client() -> LLMClient:
    return build_llm_client()


def _resolve_prompts_root(prompts_dir: Path) -> Path:
    if (prompts_dir / "v1").is_dir():
        return prompts_dir
    if (prompts_dir / "generation" / "v1").is_dir():
        return prompts_dir / "generation"
    return prompts_dir


def _build_generator(prompts_dir: Path, llm: LLMClient) -> AnswerGenerator:
    context_builder = ContextBuilder()
    resolved_root = _resolve_prompts_root(prompts_dir)
    return AnswerGenerator(
        gate=EvidenceGate(GateConfig()),
        prompts=PromptManager(resolved_root, "v1"),
        llm=llm,
        validator=AnswerValidator(ValidatorConfig()),
        build_context=lambda r: context_builder.build_labeled(r, token_budget=3500),
    )


def _audit_citations(result: RetrievalResult, answer: Any) -> list[str]:
    issues: list[str] = []
    evidence = getattr(answer, "evidence", None)
    citations = getattr(answer, "citations", None) or []

    if evidence is None and citations:
        issues.append("citations present without evidence map")
        return issues

    chunk_labels = set(getattr(evidence, "chunks", {}).keys()) if evidence else set()
    path_labels = set(getattr(evidence, "paths", {}).keys()) if evidence else set()
    valid_labels = chunk_labels | path_labels

    for c in citations:
        label = getattr(c, "label", "")
        if label not in valid_labels:
            issues.append(f"dangling citation label: {label}")

    raw_ids = [chunk.chunk_id for chunk in result.chunks if chunk.chunk_id]
    text = getattr(answer, "text", "") or ""
    leaked = [cid for cid in raw_ids if cid in text]
    if leaked:
        issues.append(f"raw chunk_ids leaked into answer text: {leaked[:5]}")

    return issues


def _run_stream_check(generator: AnswerGenerator, result: RetrievalResult) -> tuple[bool, str]:
    event_types: list[str] = []
    deltas: list[str] = []
    final_answer = None
    error_answer = None

    for event in generator.stream(result):
        event_types.append(event.type)
        if event.type == "delta":
            deltas.append(event.text or "")
        elif event.type == "done":
            final_answer = event.answer
        elif event.type == "error":
            error_answer = event.answer

    if error_answer is not None:
        return False, f"stream ended in error ({error_answer.status}): events={event_types}"
    if final_answer is None:
        return False, f"stream missing done event: events={event_types}"
    if "citations" not in event_types:
        return False, f"stream missing citations event: events={event_types}"
    if event_types.index("citations") > event_types.index("done"):
        return False, f"citations emitted after done: events={event_types}"
    if not "".join(deltas).strip():
        return False, "stream emitted no delta text"
    return True, f"events={event_types} deltas={len(deltas)} status={final_answer.status}"


def _evaluate_case(
    case: SmokeCase,
    retriever: Any,
    generator: AnswerGenerator,
    strict_citations: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    retrieval_error: str | None = None
    try:
        result: RetrievalResult = retriever.retrieve(case.spec)
    except Exception as exc:  # pragma: no cover
        return {
            "case": case.name,
            "passed": False,
            "reason": f"retriever raised {type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    attempts_before = (
        len(getattr(generator.llm, "history", []) or [])
        if hasattr(generator.llm, "history")
        else None
    )
    answer = generator.generate(result)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    usage = getattr(answer, "usage", None)
    attempts = getattr(usage, "attempts", None) or []
    llm_called = len(attempts) > 0

    failures: list[str] = []
    if answer.status not in case.allowed_statuses:
        failures.append(f"status={answer.status!r} not in {case.allowed_statuses}")
    if llm_called != case.expect_llm_call:
        failures.append(f"llm_called={llm_called} != expected {case.expect_llm_call}")
    if (
        case.name == "out_of_scope_abstain_or_clarify"
        and answer.status == "answered"
        and len(answer.citations) == 0
    ):
        failures.append("out-of-scope query answered with 0 citations")

    citation_issues = _audit_citations(result, answer)
    if citation_issues:
        failures.extend(citation_issues)

    if case.require_citations and strict_citations and not answer.citations:
        failures.append("expected >=1 citation under --strict-citations")

    stream_summary: str | None = None
    if case.check_stream and answer.status in ("answered", "partial"):
        ok, stream_summary = _run_stream_check(generator, result)
        if not ok:
            failures.append(f"stream_check_failed: {stream_summary}")

    return {
        "case": case.name,
        "passed": len(failures) == 0,
        "failures": failures,
        "status": answer.status,
        "gate_reason": answer.gate_reason,
        "chunks_retrieved": len(result.chunks),
        "paths_retrieved": len(result.paths),
        "retrieval_warnings": list(result.warnings),
        "citations_count": len(answer.citations),
        "warnings": list(answer.warnings),
        "gaps": list(answer.gaps),
        "versions": dict(getattr(answer, "versions", {}) or {}),
        "attempts": [
            {
                "model": getattr(a, "model", None),
                "outcome": getattr(a, "outcome", None),
                "streamed": getattr(a, "streamed", False),
            }
            for a in attempts
        ],
        "timings_ms": dict(getattr(answer, "timings_ms", {}) or {}),
        "stream_check": stream_summary,
        "elapsed_ms": elapsed_ms,
        "attempts_before_note": attempts_before,
        "retrieval_error": retrieval_error,
        "answer_preview": (answer.text or "")[:240],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live end-to-end smoke test for EnergyGraphRAG.")
    parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=Path("src/config/prompts/generation"),
        help="Root directory containing prompt versions (e.g. v1).",
    )
    parser.add_argument(
        "--strict-citations",
        action="store_true",
        help="Fail answered/partial cases if zero citations are returned.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON report.",
    )
    args = parser.parse_args()

    retriever, neo4j_client = _build_retriever()
    try:
        llm = _build_llm_client()
        generator = _build_generator(args.prompts_dir, llm)

        reports = [
            _evaluate_case(case, retriever, generator, strict_citations=args.strict_citations)
            for case in _default_cases()
        ]
    finally:
        neo4j_client.close()

    for rep in reports:
        mark = "PASS" if rep["passed"] else "FAIL"
        print(
            f"[{mark}] {rep['case']} | status={rep['status']} | "
            f"chunks={rep['chunks_retrieved']} paths={rep['paths_retrieved']} | "
            f"cites={rep['citations_count']} | attempts={len(rep['attempts'])} | "
            f"total={rep['elapsed_ms']}ms"
        )
        if rep.get("warnings"):
            print(f"       warnings={rep['warnings']} gaps={rep['gaps']}")
        if rep.get("stream_check"):
            print(f"       stream={rep['stream_check']}")
        if rep.get("failures"):
            print(f"       failures={rep['failures']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Wrote report to {args.json_out}")

    return 0 if all(r["passed"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())