from unittest.mock import Mock

import pandas as pd

from src.rag.document_builder import build_documents
from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore


def sample_data():
    return pd.DataFrame([
        {"country_code": "IN", "country_name": "India", "year": 2023, "indicator_code": "GDP", "indicator_name": "GDP per capita", "value": 2500.0},
        {"country_code": "KE", "country_name": "Kenya", "year": 2023, "indicator_code": "GDP", "indicator_name": "GDP per capita", "value": 2200.0},
    ])


def test_documents_preserve_citation_metadata():
    document = build_documents(sample_data())[0]
    assert document.country_code == "IN"
    assert document.year == 2023
    assert document.source == "World Bank API"
    assert "Value: 2500.00" in document.text


def test_pipeline_returns_answer_and_sources_without_real_llm():
    documents = build_documents(sample_data())
    store = VectorStore(__import__("pathlib").Path("unused"))
    store.documents = documents
    store.index = Mock()
    retriever = Mock()
    retriever.retrieve.return_value = [(documents[0], 1.0)]
    llm = Mock()
    llm.generate.return_value = "India has the higher supplied value."
    result = RAGPipeline(store, retriever, llm).query("Which country had the highest GDP per capita in 2023?")
    assert result["sources"][0]["country_code"] == "IN"
    assert result["answer"].startswith("India")
    assert "Deterministic ranking" in llm.generate.call_args[0][0]