"""Reranqueador cross-encoder opcional (fastembed, ONNX, multilíngue). `pip install "rag-cambio[dense]"`."""

from __future__ import annotations

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3-int8"


def fastembed_reranker(model: str = DEFAULT_MODEL):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    m = TextCrossEncoder(model_name=model)

    def rerank(query: str, texts: list[str]) -> list[float]:
        return [float(x) for x in m.rerank(query, texts)]

    return rerank

# Limiar do filtro semântico, escolhido só no conjunto dev (eval/run_gate.py): ponto médio entre o maior score
# fora do escopo e o menor no escopo.
DEFAULT_RERANK_MIN = -2.0


def semantic_pipeline(docs_dir="docs", **kw):
    """Perfil recomendado: cross-encoder reranqueia o top-10 e também decide se há contexto relevante (paráfrase-robusto)."""
    from .pipeline import RagPipeline

    return RagPipeline(docs_dir, reranker=fastembed_reranker(), rerank_min=DEFAULT_RERANK_MIN, **kw)
