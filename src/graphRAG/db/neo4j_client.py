"""Thin wrapper around the Neo4j driver."""
from __future__ import annotations

import time
from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from graphRAG.config import env


class Neo4jClient:
    def __init__(self) -> None:
        e = env()
        if not e.neo4j_uri:
            raise RuntimeError("NEO4J_URI is empty. Set it in .env.")
        if not e.neo4j_password:
            raise RuntimeError("NEO4J_PASSWORD is empty. Set it in .env.")
        self.database: str | None = e.neo4j_database or None
        self._driver = GraphDatabase.driver(
            e.neo4j_uri,
            auth=(e.neo4j_user, e.neo4j_password),
        )

    def wait_until_ready(self, timeout: int = 90) -> None:
        """Poll until Neo4j accepts connections or timeout expires."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._driver.verify_connectivity()
                return
            except ServiceUnavailable:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(3)

    def run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session(database=self.database) as session:
            result = session.run(query, **params)
            return [record.data() for record in result]

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Neo4jClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()