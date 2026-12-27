"""Decide, before any LLM call, whether to answer, abstain, clarify, or fail."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel

from graphRAG.generation.models import GateDecision
from graphRAG.retrieval.base import GraphPath, QuerySpec, RetrievalResult, RetrievedChunk
from graphRAG.retrieval.evidence import LabeledContext


class GateConfig(BaseModel):
    # Neo4j cosine scores are (1 + cos) / 2, so unrelated text still scores ~0.5-0.6.
    # 0.0 disables the check; calibrate from answerable vs unanswerable eval questions.
    min_vector_similarity: float = 0.0
    min_path_confidence: float = 0.5
    clarify_intents: tuple[str, ...] = ("comparison",)

    @classmethod
    def from_settings(cls, settings: Mapping) -> GateConfig:
        return cls(**dict(settings.get("generation", {}).get("gate", {})))


class EvidenceGate:
    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

    # --- optional cheap check on the QuerySpec alone, so the pipeline can skip retrieval ---
    def precheck(self, spec: QuerySpec) -> GateDecision | None:
        if spec.intent in self.config.clarify_intents and not spec.tickers:
            return GateDecision(action="clarify", reason="missing_company", missing=["company"])
        return None

    def decide(self, result: RetrievalResult) -> GateDecision:
        spec = result.query
        warnings = list(result.warnings)
        failed = {w.split(":")[0] for w in warnings if w.endswith(":error")}

        early = self.precheck(spec)
        if early is not None:
            return early.model_copy(update={"warnings": warnings})

        if not result.chunks and not result.paths:
            if failed:
                return GateDecision(action="error", reason="retrieval_failed", warnings=warnings)
            return GateDecision(action="abstain", reason="no_relevant_evidence", warnings=warnings)

        chunks = [c for c in result.chunks if self._chunk_ok(c)]
        paths = [p for p in result.paths if self._path_ok(p)]
        stats = {
            "chunks_in": len(result.chunks), "chunks_kept": len(chunks),
            "paths_in": len(result.paths), "paths_kept": len(paths),
        }
        if not chunks and not paths:
            return GateDecision(
                action="abstain", reason="no_relevant_evidence", warnings=warnings, stats=stats
            )

        return GateDecision(
            action="proceed",
            reason="ok",
            result=result.model_copy(update={"chunks": chunks, "paths": paths}),
            gaps=self._gaps(spec, chunks),
            warnings=warnings,
            stats=stats,
        )

    def recheck(self, labeled: LabeledContext) -> GateDecision | None:
        """After budgeting: guarantees no LLM call without labeled evidence."""
        if labeled.evidence.is_empty():
            return GateDecision(action="abstain", reason="empty_after_budget")
        return None

    # --- rules ---
    def _chunk_ok(self, chunk: RetrievedChunk) -> bool:
        if "graph" in chunk.sources or chunk.vector_score is None:
            return True  # graph-linked evidence has no similarity score; judged via its paths
        return chunk.vector_score >= self.config.min_vector_similarity

    def _path_ok(self, path: GraphPath) -> bool:
        has_evidence = bool(path.evidence_chunk_ids) or any(e.evidence for e in path.edges)
        confidence = min((e.confidence for e in path.edges), default=0.0)
        return has_evidence and confidence >= self.config.min_path_confidence

    @staticmethod
    def _gaps(spec: QuerySpec, chunks: list[RetrievedChunk]) -> list[str]:
        gaps: list[str] = []
        years = {c.fiscal_year for c in chunks if c.fiscal_year is not None}
        if spec.fiscal_years and years:  # paths carry no year; skip when chunks can't tell us
            gaps += [f"fiscal_year:{y}" for y in sorted(set(spec.fiscal_years) - years)]
        tickers = {c.ticker.upper() for c in chunks if c.ticker}
        if spec.tickers and tickers:
            gaps += [f"ticker:{t}" for t in sorted(set(spec.tickers) - tickers)]
        return gaps