"""Sentence-transformers embedding adapter, loaded lazily."""

from __future__ import annotations

from typing import Sequence

from src.config import settings


class EmbeddingService:
    """Create normalized local embeddings with sentence-transformers."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]):
        """Encode text into a float32 matrix suitable for cosine search."""
        if not texts:
            raise ValueError("texts must not be empty")
        return self._load().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True).astype("float32")