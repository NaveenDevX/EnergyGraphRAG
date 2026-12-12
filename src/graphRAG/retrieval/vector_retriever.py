"""Qwen-backed retrieval from the existing Neo4j Chunk vector index."""

from __future__ import annotations

from typing import Any

from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.embeddings.embedder import QwenEmbeddingService
from graphRAG.retrieval.base import BaseRetriever, QuerySpec, RetrievalResult, RetrievedChunk


class VectorRetriever(BaseRetriever):
    def __init__(
        self,
        client: Neo4jClient,
        embedder: QwenEmbeddingService,
        *,
        index_name: str = "chunk_embedding_idx",
        min_similarity: float = 0.0,
        overfetch_factor: int = 10,
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.index_name = index_name
        self.min_similarity = float(min_similarity)
        self.overfetch_factor = max(1, int(overfetch_factor))

    def retrieve(self, query: QuerySpec) -> RetrievalResult:
        vector = self.embedder.embed_query(query.normalized_query)
        candidate_k = min(max(query.top_k * self.overfetch_factor, query.top_k), 1000)
        item_filter = query.item.upper().removeprefix("ITEM ").strip() if query.item else None

        rows: list[dict[str, Any]] = self.client.run(
            """
            CALL db.index.vector.queryNodes($index_name, $candidate_k, $query_vector)
            YIELD node, score
            WHERE (size($tickers) = 0 OR toUpper(node.ticker) IN $tickers)
              AND (size($years) = 0 OR toInteger(node.fiscal_year) IN $years)
              AND (
                    $item IS NULL
                    OR toUpper(replace(coalesce(node.item, ''), 'ITEM ', '')) = $item
                  )
              AND score >= $min_similarity
            RETURN node.id AS chunk_id,
                   node.text AS text,
                   node.doc_id AS doc_id,
                   node.ticker AS ticker,
                   toInteger(node.fiscal_year) AS fiscal_year,
                   node.item AS item,
                   node.section_path AS section_path,
                   node.idx AS idx,
                   node.source_url AS source_url,
                   score
            ORDER BY score DESC
            LIMIT $top_k
            """,
            index_name=self.index_name,
            candidate_k=candidate_k,
            query_vector=vector,
            tickers=query.tickers,
            years=query.fiscal_years,
            item=item_filter,
            min_similarity=self.min_similarity,
            top_k=query.top_k,
        )
        chunks = [
            RetrievedChunk(
                **row,
                vector_score = row.get("score"),
                sources=["vector"],
            )
            for row in rows
            if row.get("chunk_id") and row.get("text")
        ]
        return RetrievalResult(query=query, route="VECTOR", chunks=chunks)