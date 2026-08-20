"""Build the persisted FAISS store from the cleaned CSV."""

from src.config import settings
from src.embeddings.embedding_service import EmbeddingService
from src.rag.document_builder import build_documents
from src.rag.vector_store import VectorStore
import pandas as pd


def main() -> None:
    data = pd.read_csv(settings.data_path)
    documents = build_documents(data)
    VectorStore(settings.vector_store_path).build(documents, EmbeddingService().encode([doc.text for doc in documents]))
    print(f"Built vector store with {len(documents)} documents")


if __name__ == "__main__":
    main()