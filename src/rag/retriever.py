"""Semantic retrieval over row-level documents."""

from __future__ import annotations

from src.embeddings.embedding_service import EmbeddingService
from src.rag.document_builder import Document
from src.rag.vector_store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, embeddings: EmbeddingService):
        self.store = store
        self.embeddings = embeddings

    def retrieve(self, question: str, top_k: int = 5) -> list[tuple[Document, float]]:
        if not question.strip():
            raise ValueError("question must not be empty")
        return self.store.search(self.embeddings.encode([question]), top_k)