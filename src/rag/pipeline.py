"""Grounded RAG orchestration and deterministic tabular calculations."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
import pandas as pd

from src.config import settings
from src.llm.ollama_client import OllamaClient
from src.rag.document_builder import Document, build_documents
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore
from src.embeddings.embedding_service import EmbeddingService

SYSTEM_PROMPT = ("You are a data analysis assistant. Answer only using the supplied retrieved World Bank data. "
                 "If the data is insufficient, say so. Do not invent values, countries, years, calculations or sources. "
                 "Where possible, reference the source rows used.")


def _deterministic_context(data: pd.DataFrame, question: str) -> tuple[pd.DataFrame, str]:
    """Add exact rankings/comparisons to the retrieved context when the question asks for them."""
    context = data.copy()
    facts: list[str] = []
    years = [int(value) for value in re.findall(r"20\d{2}", question)]
    if any(word in question.lower() for word in ("growth", "fastest", "growth rate")) and len(years) >= 2:
        start, end = min(years), max(years)
        pivot = context[context.year.isin([start, end])].pivot_table(index="country_code", columns="year", values="value", aggfunc="first").dropna()
        if start in pivot and end in pivot:
            pivot["growth_percentage"] = (pivot[end] - pivot[start]) / pivot[start] * 100
            facts.append(f"Deterministic growth from {start} to {end}: {pivot['growth_percentage'].round(2).to_dict()}")
    if any(word in question.lower() for word in ("highest", "lowest", "ranking")) and years:
        selected = context[context.year == max(years)].sort_values("value", ascending=False)
        facts.append(f"Deterministic ranking for {max(years)}: {selected[['country_code', 'value']].to_dict('records')}")
    return context, "\n".join(facts)


class RAGPipeline:
    """Retrieve documents, verify citations, and generate a grounded answer."""

    def __init__(self, store: VectorStore, retriever: Retriever, llm: OllamaClient):
        self.store, self.retriever, self.llm = store, retriever, llm

    @classmethod
    def from_csv(cls, csv_path: Path = settings.data_path, store_path: Path = settings.vector_store_path) -> "RAGPipeline":
        data = pd.read_csv(csv_path)
        documents = build_documents(data)
        store = VectorStore(store_path)
        if (store_path / "index.faiss").exists():
            store.load()
        else:
            embeddings = EmbeddingService()
            store.build(documents, embeddings.encode([doc.text for doc in documents]))
        return cls(store, Retriever(store, EmbeddingService()), OllamaClient())

    def query(self, question: str, top_k: int = 5) -> dict[str, object]:
        matches = self.retriever.retrieve(question, top_k)
        if not matches:
            raise RuntimeError("No supporting documents were retrieved")
        sources = [asdict(document) for document, _ in matches]
        context = "\n\n".join(document.text for document, _ in matches)
        all_rows = pd.DataFrame([asdict(document) for document in self.store.documents])
        _, facts = _deterministic_context(all_rows, question)
        answer = self.llm.generate(f"Retrieved context:\n{context}\n\nDeterministic calculations:\n{facts}\nQuestion: {question}", system=SYSTEM_PROMPT)
        return {"question": question, "answer": answer, "sources": sources}