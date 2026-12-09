"""Build or update embeddings for Neo4j Chunk nodes."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from graphRAG.config import settings_yaml
from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.embeddings.embedder import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    QwenEmbeddingService,
)
from graphRAG.embeddings.vector_index import Neo4jChunkVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def compute_recall_at_k(
    store: Neo4jChunkVectorStore,
    eval_file: Path,
    k_values: tuple[int, ...] = (3, 5, 8, 10),
) -> dict[int, float]:
    """Compute macro Recall@k for records with query and relevant_chunk_ids."""
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")

    dataset = json.loads(eval_file.read_text(encoding="utf-8"))
    if not isinstance(dataset, list) or not dataset:
        logger.warning("Evaluation file is empty or is not a JSON list")
        return {k: 0.0 for k in k_values}

    scores: dict[int, list[float]] = {k: [] for k in k_values}
    max_k = max(k_values)

    for entry in dataset:
        if not isinstance(entry, dict):
            logger.warning("Skipping malformed evaluation entry: expected an object")
            continue

        query = entry.get("query")
        relevant_ids = set(entry.get("relevant_chunk_ids") or [])
        ticker = entry.get("ticker")

        if not isinstance(query, str) or not query.strip() or not relevant_ids:
            continue

        hits = store.search(query=query, top_k=max_k, ticker=ticker)
        retrieved_ids = [
            hit["chunk_id"] for hit in hits if hit.get("chunk_id") is not None
        ]

        for k in k_values:
            top_ids = set(retrieved_ids[:k])
            scores[k].append(len(relevant_ids & top_ids) / len(relevant_ids))

    return {
        k: (sum(values) / len(values) if values else 0.0)
        for k, values in scores.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create or update embeddings for Neo4j Chunk nodes"
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Optional ticker filter, for example COP",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Optional JSON dataset for vector Recall@k evaluation",
    )
    args = parser.parse_args()

    config = settings_yaml()
    embedding_config: dict[str, Any] = config.get("embeddings", {})

    embedder = QwenEmbeddingService(
        model_name=str(embedding_config.get("model", DEFAULT_EMBEDDING_MODEL)),
        expected_dim=int(embedding_config.get("dimensions", DEFAULT_EMBEDDING_DIM)),
        batch_size=int(embedding_config.get("batch_size", 32)),
        normalize_embeddings=bool(embedding_config.get("normalize_embeddings", True)),
        device=embedding_config.get("device"),
    )

    client = Neo4jClient()
    try:
        client.wait_until_ready()

        store = Neo4jChunkVectorStore(
            client=client,
            embedder=embedder,
            index_name=str(embedding_config.get("index_name", "chunk_embedding_idx")),
            vector_property=str(embedding_config.get("vector_property", "embedding")),
            similarity_function=str(
                embedding_config.get("similarity_function", "cosine")
            ),
            write_batch_size=int(embedding_config.get("write_batch_size", 100)),
        )

        summary = store.sync_embeddings(ticker=args.ticker)
        logger.info(
            "Embedding sync complete: total=%d skipped=%d upserted=%d "
            "model=%s dimensions=%d",
            summary.total_chunks,
            summary.skipped_unchanged,
            summary.upserted_chunks,
            summary.model_name,
            summary.dimensions,
        )

        if args.eval_file:
            recalls = compute_recall_at_k(store, args.eval_file)
            for k, recall in recalls.items():
                logger.info("Vector Recall@%d: %.4f", k, recall)
    finally:
        client.close()


if __name__ == "__main__":
    main()
