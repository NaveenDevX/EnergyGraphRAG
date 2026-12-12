"""Bounded, provenance-aware graph traversal over the configured ontology."""

from __future__ import annotations

from collections import deque
from typing import Any

from graphRAG.config import schema_yaml
from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.retrieval.base import (
    BaseRetriever,
    GraphEdgeRef,
    GraphNodeRef,
    GraphPath,
    QuerySpec,
    RetrievalResult,
    RetrievedChunk,
)


def _normalize_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, (list, tuple, set)):
        return list(
            dict.fromkeys(
                str(item).strip() for item in value if item is not None and str(item).strip()
            )
        )
    cleaned = str(value).strip()
    return [cleaned] if cleaned else []


class GraphRetriever(BaseRetriever):
    def __init__(
        self,
        client: Neo4jClient,
        *,
        max_hops: int = 3,
        fanout_limit: int = 8,
        max_paths: int = 30,
        max_anchors: int = 5,
    ) -> None:
        self.client = client
        self.max_hops = max(1, min(int(max_hops), 3))
        self.fanout_limit = max(1, int(fanout_limit))
        self.max_paths = max(1, int(max_paths))
        self.max_anchors = max(1, int(max_anchors))
        self.relationship_types = sorted(schema_yaml().get("relationship_types", {}))

    def _resolve_anchors(self, query: QuerySpec) -> list[GraphNodeRef]:
        anchors: dict[str, GraphNodeRef] = {}
        if query.tickers:
            rows = self.client.run(
                """
                MATCH (e:Entity)
                WHERE e.type = 'Company' AND toUpper(e.ticker) IN $tickers
                RETURN e.id AS id, e.type AS type, e.name AS name
                LIMIT $limit
                """,
                tickers=query.tickers,
                limit=self.max_anchors,
            )
            for row in rows:
                anchors[row["id"]] = GraphNodeRef(**row)

        for mention in query.entity_mentions:
            if len(anchors) >= self.max_anchors:
                break
            rows = self.client.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) = toLower($mention)
                   OR any(alias IN coalesce(e.aliases, [])
                          WHERE toLower(alias) = toLower($mention))
                RETURN e.id AS id, e.type AS type, e.name AS name
                ORDER BY CASE WHEN toLower(e.name) = toLower($mention) THEN 0 ELSE 1 END
                LIMIT $limit
                """,
                mention=mention,
                limit=self.max_anchors,
            )
            for row in rows:
                anchors.setdefault(row["id"], GraphNodeRef(**row))
                if len(anchors) >= self.max_anchors:
                    break

        if not anchors:
            for mention in query.entity_mentions:
                if len(anchors) >= self.max_anchors:
                    break
                rows = self.client.run(
                    """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) CONTAINS toLower($mention)
                       OR any(alias IN coalesce(e.aliases, [])
                              WHERE toLower(alias) CONTAINS toLower($mention))
                    RETURN e.id AS id, e.type AS type, e.name AS name
                    LIMIT $limit
                    """,
                    mention=mention,
                    limit=self.max_anchors,
                )
                for row in rows:
                    anchors.setdefault(row["id"], GraphNodeRef(**row))
                    if len(anchors) >= self.max_anchors:
                        break

        return list(anchors.values())[: self.max_anchors]

    def _expand(self, node_id: str) -> list[dict[str, Any]]:
        return self.client.run(
            """
            MATCH (current:Entity {id: $node_id})-[r]-(neighbor:Entity)
            WHERE type(r) IN $relationship_types
              AND neighbor.id IS NOT NULL
            RETURN neighbor.id AS neighbor_id,
                   neighbor.type AS neighbor_type,
                   neighbor.name AS neighbor_name,
                   startNode(r).id AS source_id,
                   startNode(r).name AS source_name,
                   endNode(r).id AS target_id,
                   endNode(r).name AS target_name,
                   type(r) AS relationship_type,
                   r.edge_id AS edge_id,
                   r.confidence AS confidence,
                   r.detail AS detail,
                   r.evidence AS evidence,
                   r.chunk_ids AS chunk_ids,
                   r.doc_ids AS doc_ids
            ORDER BY coalesce(r.confidence, 0.0) DESC, neighbor.name
            LIMIT $limit
            """,
            node_id=node_id,
            relationship_types=self.relationship_types,
            limit=self.fanout_limit,
        )

    def _collect_paths(self, query: QuerySpec) -> list[GraphPath]:
        paths: list[GraphPath] = []
        signatures: set[tuple[str, ...]] = set()
        for anchor in self._resolve_anchors(query):
            queue = deque([(anchor, [anchor], [], {anchor.id}, 1.0, 0)])
            while queue and len(paths) < self.max_paths:
                current, nodes, edges, seen, score, depth = queue.popleft()
                if depth >= min(query.max_hops, self.max_hops):
                    continue
                for row in self._expand(current.id):
                    neighbor_id = row.get("neighbor_id")
                    if not neighbor_id or neighbor_id in seen:
                        continue
                    neighbor = GraphNodeRef(
                        id=neighbor_id,
                        type=row.get("neighbor_type") or "Unknown",
                        name=row.get("neighbor_name") or neighbor_id,
                    )
                    edge = GraphEdgeRef(
                        edge_id=row.get("edge_id"),
                        type=row["relationship_type"],
                        source_id=row["source_id"],
                        target_id=row["target_id"],
                        source_name=row.get("source_name") or row["source_id"],
                        target_name=row.get("target_name") or row["target_id"],
                        traversed_forward=(
                            row["source_id"] == current.id
                            and row["target_id"] == neighbor_id
                        ),
                        confidence=float(
                            row.get("confidence") if row.get("confidence") is not None else 0.5
                        ),
                        detail=row.get("detail"),
                        evidence=_normalize_str_list(row.get("evidence")),
                        chunk_ids=_normalize_str_list(row.get("chunk_ids")),
                        doc_ids=_normalize_str_list(row.get("doc_ids")),
                    )
                    next_nodes = [*nodes, neighbor]
                    next_edges = [*edges, edge]
                    path_score = score * edge.confidence * (0.85**depth)
                    signature = tuple(
                        f"{item.source_id}:{item.type}:{item.target_id}:{item.edge_id or ''}"
                        for item in next_edges
                    )
                    if signature not in signatures:
                        signatures.add(signature)
                        paths.append(
                            GraphPath(
                                nodes=next_nodes,
                                edges=next_edges,
                                score=path_score,
                            )
                        )
                    queue.append(
                        (neighbor, next_nodes, next_edges, seen | {neighbor_id}, path_score, depth + 1)
                    )
                    if len(paths) >= self.max_paths:
                        break
        paths.sort(key=lambda item: item.score, reverse=True)
        return paths

    def _evidence_chunks(self, query: QuerySpec, paths: list[GraphPath]) -> list[RetrievedChunk]:
        chunk_scores: dict[str, float] = {}
        for path in paths:
            for chunk_id in path.evidence_chunk_ids:
                chunk_scores[chunk_id] = max(chunk_scores.get(chunk_id, 0.0), path.score)
        if not chunk_scores:
            return []

        item_filter = query.item.upper().removeprefix("ITEM ").strip() if query.item else None
        rows = self.client.run(
            """
            MATCH (c:Chunk)
            WHERE c.id IN $chunk_ids
              AND (size($tickers) = 0 OR toUpper(c.ticker) IN $tickers)
              AND (size($years) = 0 OR toInteger(c.fiscal_year) IN $years)
              AND (
                    $item IS NULL
                    OR toUpper(replace(coalesce(c.item, ''), 'ITEM ', '')) = $item
                  )
            RETURN c.id AS chunk_id,
                   c.text AS text,
                   c.doc_id AS doc_id,
                   c.ticker AS ticker,
                   toInteger(c.fiscal_year) AS fiscal_year,
                   c.item AS item,
                   c.section_path AS section_path,
                   c.idx AS idx,
                   c.source_url AS source_url
            """,
            chunk_ids=list(chunk_scores),
            tickers=query.tickers,
            years=query.fiscal_years,
            item=item_filter,
        )
        chunks = [
            RetrievedChunk(
                **row,
                score=chunk_scores.get(row["chunk_id"], 0.0),
                sources=["graph"],
            )
            for row in rows
            if row.get("chunk_id") and row.get("text")
        ]
        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)[: query.top_k * 4]

    def retrieve(self, query: QuerySpec) -> RetrievalResult:
        paths = self._collect_paths(query)
        chunks = self._evidence_chunks(query, paths)
        return RetrievalResult(query=query, route="GRAPH", chunks=chunks, paths=paths)