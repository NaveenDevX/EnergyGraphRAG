"""Neo4j vector index and embedding synchronization for :Chunk nodes."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.embeddings.embedder import QwenEmbeddingService


@dataclass(frozen=True)
class SyncSummary:
    total_chunks: int
    skipped_unchanged: int
    upserted_chunks: int
    model_name: str
    dimensions: int


def _content_hash(text: str) -> str:
    canonical = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Neo4jChunkVectorStore:
    """Store chunk vectors on Chunk nodes and query a Neo4j vector index."""

    def __init__(
        self,
        client: Neo4jClient,
        embedder: QwenEmbeddingService,
        *,
        index_name: str = "chunk_embedding_idx",
        vector_property: str = "embedding",
        similarity_function: str = "cosine",
        write_batch_size: int = 100,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", index_name):
            raise ValueError("Invalid Neo4j vector index name")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", vector_property):
            raise ValueError("Invalid Neo4j vector property name")
        if similarity_function != "cosine":
            raise ValueError("This setup supports cosine similarity only")
        if write_batch_size < 1:
            raise ValueError("write_batch_size must be greater than 0")

        self.client = client
        self.embedder = embedder
        self.index_name = index_name
        self.vector_property = vector_property
        self.similarity_function = similarity_function
        self.write_batch_size = write_batch_size

        signature_data = {
            "model": embedder.model_name,
            "dimensions": embedder.expected_dim,
            "normalize_embeddings": embedder.normalize_embeddings,
            "query_prompt": "query",
            "document_prompt": None,
        }
        self.embedding_signature = hashlib.sha256(
            json.dumps(signature_data, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _execute(self, query: str, **parameters: Any) -> list[dict[str, Any]]:
        """Run Cypher using the project's Neo4jClient wrapper."""
        return self.client.run(query, **parameters)

    def initialize(self) -> None:
        """Create the vector index if absent and wait for it to become usable."""
        create_index_query = f"""
        CREATE VECTOR INDEX `{self.index_name}` IF NOT EXISTS
        FOR (c:Chunk) ON (c.`{self.vector_property}`)
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {self.embedder.expected_dim},
            `vector.similarity_function`: '{self.similarity_function}'
          }}
        }}
        """
        self._execute(create_index_query)
        self._execute(
            "CALL db.awaitIndex($index_name, 300)",
            index_name=self.index_name,
        )

    def sync_embeddings(self, ticker: str | None = None) -> SyncSummary:
        """Embed missing or changed chunks and save vectors on their Chunk nodes."""
        self.initialize()

        total_chunks = 0
        skipped_unchanged = 0
        upserted_chunks = 0
        offset = 0

        while True:
            ticker_clause = "AND c.ticker = $ticker" if ticker else ""
            rows = self._execute(
                f"""
                MATCH (c:Chunk)
                WHERE c.id IS NOT NULL
                  AND c.text IS NOT NULL
                  {ticker_clause}
                RETURN c.id AS chunk_id,
                       c.text AS text,
                       c.embedding_content_hash AS content_hash,
                       c.embedding_signature AS embedding_signature
                ORDER BY c.id
                SKIP $offset
                LIMIT $limit
                """,
                ticker=ticker,
                offset=offset,
                limit=self.write_batch_size,
            )
            if not rows:
                break

            offset += len(rows)
            total_chunks += len(rows)
            changed: list[dict[str, str]] = []

            for row in rows:
                text = row["text"]
                content_hash = _content_hash(text)

                if (
                    row["content_hash"] == content_hash
                    and row["embedding_signature"] == self.embedding_signature
                ):
                    skipped_unchanged += 1
                    continue

                changed.append(
                    {
                        "chunk_id": row["chunk_id"],
                        "text": text,
                        "content_hash": content_hash,
                    }
                )

            for start in range(0, len(changed), self.write_batch_size):
                batch = changed[start : start + self.write_batch_size]
                vectors = self.embedder.embed_documents(
                    [item["text"] for item in batch]
                )

                write_rows = [
                    {
                        "chunk_id": item["chunk_id"],
                        "content_hash": item["content_hash"],
                        "embedding": vector,
                        "embedding_signature": self.embedding_signature,
                    }
                    for item, vector in zip(batch, vectors, strict=True)
                ]

                write_query = f"""
                UNWIND $rows AS row
                MATCH (c:Chunk {{id: row.chunk_id}})
                SET c.`{self.vector_property}` = row.embedding,
                    c.embedding_content_hash = row.content_hash,
                    c.embedding_signature = row.embedding_signature
                RETURN count(c) AS written
                """
                result = self._execute(write_query, rows=write_rows)
                written = result[0]["written"] if result else 0

                if written != len(batch):
                    raise RuntimeError(
                        f"Expected to update {len(batch)} chunks, updated {written}"
                    )

                upserted_chunks += written

        return SyncSummary(
            total_chunks=total_chunks,
            skipped_unchanged=skipped_unchanged,
            upserted_chunks=upserted_chunks,
            model_name=self.embedder.model_name,
            dimensions=self.embedder.expected_dim,
        )

    def search(
        self,
        query: str,
        top_k: int = 8,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if top_k < 1:
            raise ValueError("top_k must be greater than 0")

        query_vector = self.embedder.embed_query(query)
        candidate_k = max(top_k, min(top_k * 10, 1000))

        rows = self._execute(
            """
            CALL db.index.vector.queryNodes(
                $index_name,
                $candidate_k,
                $query_vector
            )
            YIELD node, score
            WHERE $ticker IS NULL OR node.ticker = $ticker
            RETURN node.id AS chunk_id,
                   node.text AS text,
                   node.ticker AS ticker,
                   score
            ORDER BY score DESC
            LIMIT $top_k
            """,
            index_name=self.index_name,
            candidate_k=candidate_k,
            query_vector=query_vector,
            ticker=ticker,
            top_k=top_k,
        )
        return rows