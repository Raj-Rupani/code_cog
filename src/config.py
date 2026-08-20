"""Central configuration loaded from environment variables."""

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    world_bank_base_url: str = os.getenv("WORLD_BANK_BASE_URL", "https://api.worldbank.org/v2")
    world_bank_timeout: float = float(os.getenv("WORLD_BANK_TIMEOUT", "30"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    data_path: Path = ROOT_DIR / os.getenv("DATA_PATH", "data/gdp_per_capita.csv")
    vector_store_path: Path = ROOT_DIR / os.getenv("VECTOR_STORE_PATH", "data/vector_store")
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))


settings = Settings()