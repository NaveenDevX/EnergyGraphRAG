"""Embedding service layer which uses Qwen3 as Embedding model."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_DIM = 1024
MODEL_MAX_DIM = 1024
MODEL_MIN_DIM = 32


def _resolve_device(device: str | None = None) -> str:
    if device and device.strip():
        return device.strip()
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=2)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    logger.info("Loading embedding model %s on %s", model_name, device)
    if device == "cpu":
        model = SentenceTransformer(
            model_name, device = device, model_kwargs={"dtype": torch.float32},
        )
    else:
        model = SentenceTransformer(
            model_name, device = device,
        )
    logger.info("Embedding model loaded successfully on %s", device)
    return model


class QwenEmbeddingService:
    """Encode documents and retrieval queries with Qwen3 Embedding."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        expected_dim: int = DEFAULT_EMBEDDING_DIM,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name.strip()
        self.expected_dim = int(expected_dim)
        self.batch_size = int(batch_size)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.device = _resolve_device(device)

        if not self.model_name:
            raise ValueError("model_name must not be empty")
        if not MODEL_MIN_DIM <= self.expected_dim <= MODEL_MAX_DIM:
            raise ValueError("Qwen3-Embedding-0.6B dimensions must be from 32 to 1024")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self.model = _load_model(self.model_name, self.device)

    @staticmethod
    def _clean_texts(texts: Sequence[str], label: str) -> list[str]:
        cleaned: list[str] = []
        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{label} at index {i} must be non-empty text")
            cleaned.append(text.strip())
        return cleaned

    def _encode(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            prompt_name="query" if is_query else None,
            truncate_dim=self.expected_dim,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors)

        expected_shape = (len(texts), self.expected_dim)
        if matrix.shape != expected_shape:
            raise ValueError(
                f"Unexpected embedding shape {matrix.shape}; expected {expected_shape}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("Embedding output contains NaN or Inf")

        return matrix.astype(np.float32).tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if len(texts) == 0:
            return []
        return self._encode(
            self._clean_texts(texts, "Document"),
            is_query=False,
        )

    def embed_query(self, query: str) -> list[float]:
        return self._encode(
            self._clean_texts([query], "Query"),
            is_query=True,
        )[0]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        if len(queries) == 0:
            return []
        return self._encode(
            self._clean_texts(queries, "Query"),
            is_query=True,
        )