"""Idempotently write extracted chunks and evidence-backed relationships to Neo4j."""
from __future__ import annotations

import hashlib
import re

from graphRAG.config import settings_yaml
from graphRAG.models.schema import (
    BASIN_SEEDS,
    CLOSED_TYPES,
    REL_TYPES,
    Chunk,
    Edge,
    EntityRef,
    Extraction,
    Node,
    canonical_closed,
)

_CORPORATE_SUFFIX_RE = re.compile(
    r"\b(incorporated|corporation|company|limited|llc|ltd|lp)\b"
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_REL_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _normalize(value: str) -> str:
    raw_cleaned = _NON_ALNUM_RE.sub(" ", value.lower()).strip()
    without_suffixes = _CORPORATE_SUFFIX_RE.sub(" ", raw_cleaned)
    normalized = _NON_ALNUM_RE.sub(" ", without_suffixes).strip()
    return normalized or raw_cleaned


def _entity_node(ref: EntityRef) -> Node:
    raw_name = ref.name.strip()
    canonical = raw_name
    aliases = [raw_name] if raw_name else []
    properties: dict = {}

    if ref.type == "Company":
        target_key = _normalize(raw_name)
        for company in settings_yaml().get("universe", []):
            names = [company["name"], *company.get("aliases", [])]
            if target_key and target_key in {
                _normalize(name) for name in names if _normalize(name)
            }:
                canonical = company["name"]
                aliases.extend(names)
                if "ticker" in company:
                    properties["ticker"] = company["ticker"]
                if "role" in company:
                    properties["role"] = company["role"]
                break
    elif ref.type == "Basin":
        key = _normalize(raw_name)
        for basin, spec in BASIN_SEEDS.items():
            names = [basin, *spec.get("aliases", [])]
            if key and key in {_normalize(name) for name in names if _normalize(name)}:
                canonical = basin
                aliases.extend(names)
                if spec.get("parent"):
                    properties["parent"] = spec["parent"]
                break
    elif ref.type in CLOSED_TYPES:
        canonical = canonical_closed(ref.type, raw_name) or raw_name

    norm_key = _normalize(canonical) or raw_name.lower()
    entity_key = f"{ref.type}:{norm_key}"
    node_id = hashlib.sha256(entity_key.encode("utf-8")).hexdigest()[:32]
    return Node(
        id=node_id,
        type=ref.type,
        name=canonical,
        aliases=sorted({alias for alias in aliases if alias and alias != canonical}),
        properties=properties,
    )


def _write_node(client, node: Node) -> None:
    client.run(
        """MERGE (n:Entity {id: $id})
        SET n.type = $type, n.name = $name
        SET n += $properties
        SET n.aliases = reduce(acc = [], x IN coalesce(n.aliases, []) + $aliases |
            CASE WHEN x IN acc THEN acc ELSE acc + x END)""",
        id=node.id,
        type=node.type,
        name=node.name,
        properties=node.properties,
        aliases=node.aliases,
    )


def _write_chunk(client, chunk: Chunk) -> None:
    client.run(
        """MERGE (c:Chunk {id: $chunk_id})
        SET c.doc_id = $doc_id, c.ticker = $ticker, c.fiscal_year = $fiscal_year,
            c.item = $item, c.section_path = $section_path, c.idx = $idx,
            c.text = $text, c.chunk_hash = $chunk_hash,
            c.source_url = $source_url, c.document_hash = $document_hash""",
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        ticker=chunk.ticker,
        fiscal_year=chunk.fiscal_year,
        item=chunk.item,
        section_path=chunk.section_path,
        idx=chunk.idx,
        text=chunk.text,
        chunk_hash=chunk.chunk_hash,
        source_url=getattr(chunk, "source_url", None),
        document_hash=getattr(chunk, "document_hash", None),
    )


def _write_edge(client, edge: Edge) -> None:
    if edge.rel not in REL_TYPES or not _REL_LABEL_RE.match(edge.rel):
        raise ValueError(f"Unsafe or unknown relationship type: {edge.rel}")

    chunk_id = edge.chunk_ids[0] if edge.chunk_ids else None
    doc_id = edge.doc_ids[0] if edge.doc_ids else None
    evidence = edge.evidence[0] if edge.evidence else None

    edge_id = hashlib.sha256(f"{edge.src}:{edge.rel}:{edge.tgt}".encode()).hexdigest()[
        :32
    ]

    query = f"""MATCH (s:Entity {{id: $src}})
    MATCH (t:Entity {{id: $tgt}})
    MERGE (s)-[r:{edge.rel} {{edge_id: $edge_id}}]->(t)
    SET r.chunk_ids = CASE
            WHEN $chunk_id IS NULL OR $chunk_id IN coalesce(r.chunk_ids, [])
            THEN coalesce(r.chunk_ids, [])
            ELSE coalesce(r.chunk_ids, []) + [$chunk_id]
        END,
        r.doc_ids = CASE
            WHEN $doc_id IS NULL OR $doc_id IN coalesce(r.doc_ids, [])
            THEN coalesce(r.doc_ids, [])
            ELSE coalesce(r.doc_ids, []) + [$doc_id]
        END,
        r.evidence = CASE
            WHEN $evidence IS NULL OR $evidence IN coalesce(r.evidence, [])
            THEN coalesce(r.evidence, [])
            ELSE coalesce(r.evidence, []) + [$evidence]
        END,
        r.confidence = CASE
            WHEN r.confidence IS NULL OR ($confidence IS NOT NULL AND r.confidence < $confidence)
            THEN $confidence
            ELSE r.confidence
        END,
        r.detail = coalesce($detail, r.detail)"""

    client.run(
        query,
        src=edge.src,
        tgt=edge.tgt,
        edge_id=edge_id,
        chunk_id=chunk_id,
        doc_id=doc_id,
        evidence=evidence,
        confidence=edge.confidence,
        detail=edge.detail,
    )


def write_chunk_extraction(
    client, chunk: Chunk, extraction: Extraction
) -> dict[str, int]:
    """Persist the source chunk and its extracted facts; safe to rerun for the same chunk."""
    _write_chunk(client, chunk)
    edge_count = 0
    entity_ids: set[str] = set()

    for relationship in extraction.relationships:
        source = _entity_node(relationship.source)
        target = _entity_node(relationship.target)
        if source.id == target.id:
            continue
        _write_node(client, source)
        _write_node(client, target)
        entity_ids.update((source.id, target.id))
        edge = Edge(
            src=source.id,
            tgt=target.id,
            rel=relationship.type,
            chunk_ids=[chunk.chunk_id],
            doc_ids=[chunk.doc_id],
            confidence=relationship.confidence,
            evidence=[relationship.evidence],
            detail=relationship.detail,
        )
        _write_edge(client, edge)
        edge_count += 1

    return {"chunks": 1, "entities": len(entity_ids), "relationships": edge_count}