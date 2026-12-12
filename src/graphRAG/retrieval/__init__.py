"""Retrieval contracts and Neo4j-backed retrievers."""

from graphRAG.retrieval.base import (
    BaseRetriever,
    GraphEdgeRef,
    GraphNodeRef,
    GraphPath,
    QueryIntent,
    QueryRoute,
    QuerySpec,
    RetrievalResult,
    RetrievedChunk,
)
from graphRAG.retrieval.context_builder import ContextBuilder
from graphRAG.retrieval.evidence import (
    ChunkEvidence,
    EvidenceMap,
    LabeledContext,
    PathEvidence,
)
from graphRAG.retrieval.graph_retriever import GraphRetriever
from graphRAG.retrieval.hybrid_retriever import HybridRetriever
from graphRAG.retrieval.query_processor import QueryProcessor
from graphRAG.retrieval.vector_retriever import VectorRetriever

__all__ = [
    "BaseRetriever",
    "ChunkEvidence",
    "ContextBuilder",
    "EvidenceMap",
    "GraphEdgeRef",
    "GraphNodeRef",
    "GraphPath",
    "GraphRetriever",
    "HybridRetriever",
    "LabeledContext",
    "PathEvidence",
    "QueryIntent",
    "QueryProcessor",
    "QueryRoute",
    "QuerySpec",
    "RetrievalResult",
    "RetrievedChunk",
    "VectorRetriever",
]