"""API HTTP (FastAPI). Rodar: `uvicorn rag_cambio.api:app` (variável RAG_DOCS aponta a pasta de documentos)."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .ops import install as install_ops  # noqa: E402
from .pipeline import RagPipeline

app = FastAPI(title="RAG Câmbio", version="0.3.0")
install_ops(app)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)


class CitationOut(BaseModel):
    number: int
    source: str
    section: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    mode: str
    citations: list[CitationOut]


@lru_cache(maxsize=1)
def pipeline() -> RagPipeline:
    docs = os.getenv("RAG_DOCS", "docs")
    if os.getenv("RAG_SEMANTIC") == "1":  # perfil recomendado: exige `pip install ".[dense]"` (baixa o modelo na 1ª vez)
        from .rerank import semantic_pipeline

        return semantic_pipeline(docs)
    return RagPipeline(docs, recursive=os.getenv("RAG_RECURSIVE") == "1")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipeline().retriever.chunks), "mode": pipeline().generator.mode}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    p = pipeline()
    p.k = req.k
    a = p.ask(req.question)
    return AskResponse(answer=a.text, refused=a.refused, mode=a.mode,
                       citations=[CitationOut(**c.__dict__) for c in a.citations])
