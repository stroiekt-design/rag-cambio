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


def corpus_real_pipeline(docs_dir="docs_bcb", generator=None, **kw):
    """Perfil medido em documentos reais (eval/real): e5-large com título + cross-encoder; o score do cross-encoder também filtra.

    O limiar `REAL_RERANK_MIN` foi escolhido só no conjunto dev de `eval/real` (ver documentacao/RESULTADOS_CORPUS_REAL.md).
    """
    from .dense import e5_encoders
    from .ingest import build_chunks
    from .pipeline import RagPipeline
    from .retriever import Retriever

    passages, queries = e5_encoders()
    retriever = Retriever(
        build_chunks(docs_dir), method="dense", dense_encoder=passages, dense_query_encoder=queries, context_title=True,
        reranker=fastembed_reranker(), rerank_top=10, rerank_min=REAL_RERANK_MIN,
    )
    return RagPipeline(docs_dir, generator=generator, retriever=retriever, **kw)


# Limiar do filtro no corpus real: preenchido por eval/real/run_real.py (valor do dev). Valor do dev em eval/real (-2.10).
REAL_RERANK_MIN = -2.1
