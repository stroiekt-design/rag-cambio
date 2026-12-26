"""Métricas de recuperação e de qualidade da resposta, com intervalos de confiança por bootstrap."""

from __future__ import annotations

import math
import re

import numpy as np

from .retriever import analyze


# ------------------------------------------------------------- recuperação
def hit_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """1 se algum trecho relevante aparece entre os k primeiros."""
    return float(any(i in relevant for i in ranked[:k]))


def reciprocal_rank(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    for position, i in enumerate(ranked[:k], start=1):
        if i in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int = 10) -> float:
    """nDCG com relevância binária."""
    dcg = sum(1.0 / math.log2(pos + 1) for pos, i in enumerate(ranked[:k], start=1) if i in relevant)
    ideal = sum(1.0 / math.log2(pos + 1) for pos in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---------------------------------------------------------------- estatística
def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Média e intervalo de confiança percentil (1 - alpha) por bootstrap sobre as perguntas."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Diferença média (a - b) com IC 95%, pareada por pergunta."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(diff.tolist(), n_boot=n_boot, seed=seed)


# ------------------------------------------------------------ qualidade da resposta
_CITATION = re.compile(r"\[(\d+)\]")


def citation_validity(answer: str, n_sources: int) -> float:
    """Fração das citações [n] do texto que apontam para um trecho existente (1.0 se não há citações inválidas)."""
    cited = [int(n) for n in _CITATION.findall(answer)]
    if not cited:
        return 0.0
    return sum(1 <= n <= n_sources for n in cited) / len(cited)


def groundedness(answer: str, contexts: list[str]) -> float:
    """Fração dos termos de conteúdo da resposta que aparecem nos trechos recuperados.

    Medida lexical e barata de ancoragem (faithfulness): não detecta contradições sutis,
    mas sinaliza respostas que trazem termos ausentes do contexto.
    """
    answer_terms = set(analyze(_CITATION.sub(" ", answer)))
    if not answer_terms:
        return 0.0
    context_terms = set(analyze(" ".join(contexts)))
    return len(answer_terms & context_terms) / len(answer_terms)
