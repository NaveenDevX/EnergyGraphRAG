"""Route, run, deduplicate, and fuse vector and graph retrieval results."""

from __future__ import annotations

import logging
from collections.abc import Callable

from graphRAG.retrieval.base import QuerySpec, RetrievalResult, RetrievedChunk
from graphRAG.retrieval.graph_retriever import GraphRetriever
from graphRAG.retrieval.query_processor import QueryProcessor
from graphRAG.retrieval.vector_retriever import VectorRetriever

log = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        graph_retriever: GraphRetriever,
        query_processor: QueryProcessor | None = None,
        *,
        rrf_k: int = 60,
        fallback_to_vector: bool = True,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.graph_retriever = graph_retriever
        self.query_processor = query_processor or QueryProcessor()
        self.rrf_k = max(1, int(rrf_k))
        self.fallback_to_vector = fallback_to_vector

    @staticmethod
    def _safe(
        name: str,
        warnings: list[str],
        fn: Callable[[QuerySpec], RetrievalResult],
        spec: QuerySpec,
    ) -> RetrievalResult | None:
        """One retriever failing must not take the request down; the gate sees the warning."""
        try:
            return fn(spec)
        except Exception:
            log.exception("%s retrieval failed", name)
            warnings.append(f"{name}:error")
            return None

    def retrieve(self, query: str | QuerySpec) -> RetrievalResult:
        spec = query if isinstance(query, QuerySpec) else self.query_processor.process(query)
        warnings: list[str] = []
        vector_result = None
        graph_result = None

        if spec.route in {"VECTOR", "BOTH"}:
            vector_result = self._safe("vector", warnings, self.vector_retriever.retrieve, spec)
        if spec.route in {"GRAPH", "BOTH"}:
            graph_result = self._safe("graph", warnings, self.graph_retriever.retrieve, spec)

        # A graph-only route that finds nothing should still get a chance via vector search.
        if (
            self.fallback_to_vector
            and spec.route == "GRAPH"
            and vector_result is None
            and (graph_result is None or not (graph_result.paths or graph_result.chunks))
        ):
            vector_result = self._safe("vector", warnings, self.vector_retriever.retrieve, spec)
            if vector_result is not None:
                warnings.append("graph:empty_fallback_vector")

        fused: dict[str, RetrievedChunk] = {}
        fused_scores: dict[str, float] = {}
        for result in (vector_result, graph_result):
            if result is None:
                continue
            for rank, chunk in enumerate(result.chunks, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
                    1.0 / (self.rrf_k + rank)
                )
                existing = fused.get(chunk.chunk_id)
                if existing is None:
                    fused[chunk.chunk_id] = chunk.model_copy(deep=True)
                else:
                    existing.sources = list(dict.fromkeys([*existing.sources, *chunk.sources]))
                    if chunk.vector_score is not None and (
                        existing.vector_score is None or chunk.vector_score > existing.vector_score
                    ):
                        existing.vector_score = chunk.vector_score
                    for field in (
                        "text", "doc_id", "ticker", "fiscal_year", "item",
                        "section_path", "idx", "source_url",
                    ):
                        if getattr(existing, field) is None and getattr(chunk, field) is not None:
                            setattr(existing, field, getattr(chunk, field))

        ranked_chunks = [
            chunk.model_copy(update={"score": fused_scores[chunk_id]})
            for chunk_id, chunk in fused.items()
        ]
        ranked_chunks.sort(key=lambda chunk: chunk.score, reverse=True)

        paths = []
        path_signatures: set[tuple[str, ...]] = set()
        if graph_result:
            for path in sorted(graph_result.paths, key=lambda item: item.score, reverse=True):
                signature = tuple(
                    f"{edge.source_id}:{edge.type}:{edge.target_id}:{edge.edge_id or ''}"
                    for edge in path.edges
                )
                if signature not in path_signatures:
                    path_signatures.add(signature)
                    paths.append(path)

        return RetrievalResult(
            query=spec,
            route=spec.route,
            chunks=ranked_chunks[: spec.top_k],
            paths=paths,
            warnings=warnings,
        )