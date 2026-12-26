"""Funções compartilhadas pelos scripts de avaliação."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_cambio.ingest import build_chunks  # noqa: E402
from rag_cambio.metrics import hit_at_k, ndcg_at_k, reciprocal_rank  # noqa: E402
from rag_cambio.retriever import Retriever  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.json"
DOCS = ROOT / "docs"


def load_questions(split: str | None = None, kind: str | None = None) -> list[dict]:
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    return [q for q in qs if (split is None or q["split"] == split) and (kind is None or q["type"] == kind)]


def relevant_set(chunks, q: dict) -> set[int]:
    return {i for i, c in enumerate(chunks) if c.source == q["source"] and c.section == q["section"]}


def retrieval_scores(retriever: Retriever, questions: list[dict], method: str, n: int = 10, **kw) -> dict[str, list[float]]:
    """Métricas por pergunta (listas alinhadas) para um método de ranqueamento, sem filtro de relevância."""
    out: dict[str, list[float]] = {"hit@1": [], "hit@3": [], "hit@5": [], "mrr": [], "ndcg@10": []}
    for q in questions:
        ranked = [i for i, _ in retriever.rank(q["question"], method, n=n)]
        rel = relevant_set(retriever.chunks, q)
        out["hit@1"].append(hit_at_k(ranked, rel, 1))
        out["hit@3"].append(hit_at_k(ranked, rel, 3))
        out["hit@5"].append(hit_at_k(ranked, rel, 5))
        out["mrr"].append(reciprocal_rank(ranked, rel, n))
        out["ndcg@10"].append(ndcg_at_k(ranked, rel, n))
    return out


def gate_accuracy(retriever: Retriever, in_scope: list[dict], oos: list[dict], method: str, **gate) -> dict[str, float]:
    """Taxa de aceitação correta (no escopo) e de recusa correta (fora do escopo) do filtro de relevância."""
    accepted = sum(bool(retriever.search(q["question"], method=method, **gate)) for q in in_scope)
    refused = sum(not retriever.search(q["question"], method=method, **gate) for q in oos)
    acc, ref = accepted / len(in_scope), refused / len(oos)
    return {"accept_in_scope": acc, "refuse_oos": ref, "balanced": (acc + ref) / 2}


def build(**kw) -> Retriever:
    return Retriever(build_chunks(DOCS), **kw)


def timed(fn, repeat: int = 1):
    start = time.perf_counter()
    for _ in range(repeat):
        result = fn()
    return result, (time.perf_counter() - start) / repeat
