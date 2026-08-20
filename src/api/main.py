"""HTTP interface for grounded data questions."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag.pipeline import RAGPipeline

app = FastAPI(title="World Bank Grounded RAG")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query(request: QueryRequest) -> Dict[str, Any]:
    try:
        return RAGPipeline.from_csv().query(request.question)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Data or vector store is not available") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc