"""Interactive CLI for grounded RAG questions."""

from src.config import settings
from src.rag.pipeline import RAGPipeline


def main() -> None:
    pipeline = RAGPipeline.from_csv()
    question = input("Question: ").strip()
    result = pipeline.query(question, settings.rag_top_k)
    print(f"\nAnswer:\n{result['answer']}\n\nSources:")
    for source in result["sources"]:
        print(f"- {source['country']}, {source['year']}, {source['value']:.2f}, {source['source']}")


if __name__ == "__main__":
    main()