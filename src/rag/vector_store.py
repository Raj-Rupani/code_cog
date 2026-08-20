"""FAISS-backed vector store with JSON metadata for transparent citations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.rag.document_builder import Document


class VectorStore:
    """Persist embeddings and documents together."""

    def __init__(self, path: Path):
        self.path = path
        self.index = None
        self.documents: list[Document] = []

    def build(self, documents: list[Document], embeddings: np.ndarray) -> None:
        if not documents or len(documents) != len(embeddings):
            raise ValueError("documents and embeddings must be non-empty and have matching lengths")
        import faiss
        self.path.mkdir(parents=True, exist_ok=True)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.asarray(embeddings, dtype="float32"))
        self.documents = documents
        faiss.write_index(self.index, str(self.path / "index.faiss"))
        (self.path / "documents.json").write_text(json.dumps([doc.metadata() for doc in documents]), encoding="utf-8")

    def load(self) -> None:
        import faiss
        self.index = faiss.read_index(str(self.path / "index.faiss"))
        records = json.loads((self.path / "documents.json").read_text(encoding="utf-8"))
        self.documents = [Document(**{key: record[key] for key in ("text", "country", "country_code", "year", "indicator", "source", "value")}) for record in records]

    def search(self, embedding: np.ndarray, top_k: int) -> list[tuple[Document, float]]:
        if self.index is None:
            raise RuntimeError("Vector store has not been built or loaded")
        scores, indices = self.index.search(np.asarray(embedding, dtype="float32"), min(top_k, len(self.documents)))
        return [(self.documents[index], float(score)) for index, score in zip(indices[0], scores[0]) if index >= 0]