"""Uniqueness constraints and indexes, generated from the schema.

The uniqueness constraint on Entity.id is what makes MERGE idempotent: re-running ingestion
updates nodes instead of duplicating them.
"""
from __future__ import annotations

import re
from typing import Any

from graphRAG.models.schema import REL_TYPES

_REL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def statements() -> list[str]:
    stmts = [
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
        "CREATE INDEX entity_type IF NOT EXISTS FOR (n:Entity) ON (n.type)",
        "CREATE INDEX entity_ticker IF NOT EXISTS FOR (n:Entity) ON (n.ticker)",
        # Used at query time to link entities mentioned in a question to node ids (matches aliases too).
        "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:Entity) ON EACH [n.name, n.aliases]",
    ]
    for rel in sorted(REL_TYPES):
        if not _REL_IDENT_RE.fullmatch(rel):
            raise ValueError(f"Unsafe relationship identifier for index: {rel!r}")
        stmts.append(
            f"CREATE INDEX rel_{rel.lower()}_conf IF NOT EXISTS FOR ()-[e:{rel}]-() ON (e.confidence)"
        )
    return stmts


def apply(client: Any) -> None:
    for stmt in statements():
        client.run(stmt)


def show(client: Any) -> dict[str, list[str]]:
    constraints = [
        str(r["name"])
        for r in client.run("SHOW CONSTRAINTS YIELD name RETURN name ORDER BY name")
        if r.get("name") is not None
    ]
    indexes = [
        str(r["name"])
        for r in client.run("SHOW INDEXES YIELD name RETURN name ORDER BY name")
        if r.get("name") is not None
    ]
    return {
        "constraints": constraints,
        "indexes": indexes,
    }