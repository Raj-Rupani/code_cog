"""Main project checker; reports failures instead of hiding optional services."""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(name: str, function) -> bool:
    try:
        function()
        print(f"[PASS] {name}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}\nReason: {exc}")
        return False


def main() -> int:
    results = []
    results.append(check("Python environment", lambda: sys.version_info >= (3, 10)))
    required = ["pandas", "requests", "fastapi", "numpy"]
    results.append(check("Dependencies", lambda: [importlib.import_module(name) for name in required]))
    required_paths = ["data", "data/vector_store", "src", "tests", "notebooks", "outputs"]
    results.append(check("Project folders", lambda: all((ROOT / path).is_dir() for path in required_paths)))
    required_files = ["README.md", "requirements.txt", ".gitignore", "data/gdp_per_capita.csv", "scripts/fetch_data.py", "scripts/build_rag.py", "scripts/run_rag.py", "scripts/validate.py", "src/mcp_server.py"]
    results.append(check("Required files", lambda: all((ROOT / path).is_file() for path in required_files)))
    csv_path = ROOT / "data/gdp_per_capita.csv"
    def csv_check():
        data = pd.read_csv(csv_path)
        expected = {"country_code", "country_name", "year", "indicator_code", "indicator_name", "value"}
        assert expected.issubset(data.columns)
        assert set(data.country_code) == {"IN", "KE", "BR", "ID", "NG"}
        assert not data.duplicated(["country_code", "year"]).any()
        assert set(data.year).issubset(set(range(2015, 2024)))
    results.append(check("CSV output and data contract", csv_check) if csv_path.exists() else check("CSV output and data contract", lambda: (_ for _ in ()).throw(FileNotFoundError(csv_path))))
    from src.config import settings
    from src.world_bank.client import WorldBankClient
    from src.llm.ollama_client import OllamaClient
    results.append(check("World Bank API", lambda: WorldBankClient().fetch_indicator(["IN"], "NY.GDP.PCAP.CD", 2023, 2023)))
    ollama = OllamaClient()
    results.append(check("Ollama connection", lambda: (_ for _ in ()).throw(ConnectionError(f"Ollama is not running on {settings.ollama_base_url}")) if not ollama.health_check() else None))
    results.append(check("Configured Ollama model", lambda: (_ for _ in ()).throw(RuntimeError(f"Model {settings.ollama_model} is not available")) if not ollama.model_available() else None))
    def embedding_check():
        from src.embeddings.embedding_service import EmbeddingService
        assert EmbeddingService().encode(["validation text"]).shape[0] == 1
    results.append(check("Embedding model", embedding_check))
    def vector_check():
        from src.rag.document_builder import build_documents
        from src.rag.vector_store import VectorStore
        from src.embeddings.embedding_service import EmbeddingService
        documents = build_documents(pd.read_csv(csv_path))
        store = VectorStore(settings.vector_store_path)
        if not (settings.vector_store_path / "index.faiss").exists():
            store.build(documents, EmbeddingService().encode([doc.text for doc in documents]))
        else:
            store.load()
        assert store.documents
    results.append(check("Vector store", vector_check))
    def retrieval_check():
        from src.rag.pipeline import RAGPipeline
        result = RAGPipeline.from_csv().retriever.retrieve("highest GDP per capita in 2023", 3)
        assert result and all(item[0].source for item in result)
    results.append(check("RAG retrieval and citations", retrieval_check))
    results.append(check("LLM generation", lambda: ollama.generate("Reply with the word PASS.") if ollama.health_check() and ollama.model_available() else (_ for _ in ()).throw(ConnectionError("Ollama health/model check failed"))))
    def api_check():
        from src.api.main import health
        assert health() == {"status": "ok"}
    results.append(check("FastAPI import and health", api_check))
    results.append(check("MCP import", lambda: importlib.import_module("src.mcp.server")))
    results.append(check("Automated tests", lambda: subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True, capture_output=True, text=True)))
    print("\nPROJECT VALIDATION RESULT")
    print("PROJECT VALIDATION PASSED" if all(results) else "PROJECT VALIDATION FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())