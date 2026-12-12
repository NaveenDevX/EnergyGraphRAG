"""Shared query and retrieval contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QueryRoute = Literal["VECTOR", "GRAPH", "BOTH"]
QueryIntent = Literal["semantic", "relational", "summary", "comparison", "lookup"]


class QuerySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    raw_query: str = Field(min_length=1)
    normalized_query: str = Field(min_length=1)
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    entity_mentions: list[str] = Field(default_factory=list)
    item: str | None = None
    intent: QueryIntent = "semantic"
    route: QueryRoute = "VECTOR"
    top_k: int = Field(default=8, ge=1, le=100)
    max_hops: int = Field(default=3, ge=1, le=3)

    @model_validator(mode="after")
    def normalize_filters(self) -> QuerySpec:
        self.tickers = list(
            dict.fromkeys(t.upper().strip() for t in self.tickers if t and t.strip())
        )
        self.fiscal_years = list(dict.fromkeys(self.fiscal_years))
        self.entity_mentions = list(
            dict.fromkeys(mention.strip() for mention in self.entity_mentions if mention and mention.strip())
        )
        if self.item:
            cleaned = self.item.strip().upper()
            self.item = cleaned.removeprefix("ITEM ").strip() or None
        return self


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    doc_id: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    item: str | None = None
    section_path: str | None = None
    idx: int | None = None
    source_url: str | None = None
    score: float = 0.0
    vector_score: float | None = None
    sources: list[Literal["vector", "graph"]] = Field(default_factory=list)


class GraphNodeRef(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    type: str
    name: str


class GraphEdgeRef(BaseModel):
    model_config = ConfigDict(extra="ignore")

    edge_id: str | None = None
    type: str
    source_id: str
    target_id: str
    source_name: str
    target_name: str
    traversed_forward: bool = True
    confidence: float = 1.0
    detail: str | None = None
    evidence: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)

    @field_validator("evidence", mode="before")
    @classmethod
    def coerce_evidence(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip() for item in value if item is not None and str(item).strip()]
        return [str(value).strip()] if str(value).strip() else []

    @field_validator("chunk_ids", "doc_ids", mode="before")
    @classmethod
    def coerce_str_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple, set)):
            return list(
                dict.fromkeys(
                    str(item).strip() for item in value if item is not None and str(item).strip()
                )
            )
        return []


class GraphPath(BaseModel):
    model_config = ConfigDict(extra="ignore")

    nodes: list[GraphNodeRef]
    edges: list[GraphEdgeRef]
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    score: float = 0.0

    @model_validator(mode="after")
    def validate_path_shape(self) -> GraphPath:
        if len(self.nodes) < 2 or len(self.edges) != len(self.nodes) - 1:
            raise ValueError("A graph path must contain one more node than edge")
        if not self.evidence_chunk_ids:
            self.evidence_chunk_ids = list(
                dict.fromkeys(
                    chunk_id.strip()
                    for edge in self.edges
                    for chunk_id in edge.chunk_ids
                    if chunk_id and chunk_id.strip()
                )
            )
        else:
            self.evidence_chunk_ids = list(
                dict.fromkeys(
                    chunk_id.strip()
                    for chunk_id in self.evidence_chunk_ids
                    if chunk_id and chunk_id.strip()
                )
            )
        return self


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: QuerySpec
    route: QueryRoute
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory = list)


class BaseRetriever(ABC):
    """Synchronous retriever contract, matching the project's Neo4jClient."""

    @abstractmethod
    def retrieve(self, query: QuerySpec) -> RetrievalResult:
        raise NotImplementedError