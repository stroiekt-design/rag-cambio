"""Ajusta hiperparâmetros usando SOMENTE o conjunto dev (o conjunto de teste não é tocado).

Uso: python eval/tune.py
"""

from __future__ import annotations

import itertools
import json

import numpy as np
from common import ROOT, build, gate_accuracy, load_questions, retrieval_scores

dev_in = load_questions("dev", "in_scope")
dev_oos = load_questions("dev", "out_of_scope")


def mrr(retriever, method) -> float:
    return float(np.mean(retrieval_scores(retriever, dev_in, method)["mrr"]))


best = {}

grid = list(itertools.product([0.9, 1.2, 1.5, 2.0], [0.4, 0.6, 0.75, 0.9]))
results = [(mrr(build(bm25_k1=k1, bm25_b=b), "bm25"), k1, b) for k1, b in grid]
score, k1, b = max(results, key=lambda r: (r[0], -abs(r[1] - 1.5), -abs(r[2] - 0.75)))
best["bm25"] = {"k1": k1, "b": b, "dev_mrr": round(score, 4)}
print(f"BM25: k1={k1} b={b} MRR dev={score:.4f}  (padrão 1.5/0.75: {mrr(build(), 'bm25'):.4f})")

results = [(mrr(build(lsa_dims=d), "lsa"), d) for d in [8, 16, 24, 32, 48]]
score, dims = max(results, key=lambda r: (r[0], -r[1]))
best["lsa"] = {"dims": dims, "dev_mrr": round(score, 4)}
print(f"LSA: dims={dims} MRR dev={score:.4f}")

results = [(mrr(build(bm25_k1=k1, bm25_b=b, lsa_dims=dims, rrf_k=rk), "hybrid"), rk) for rk in [5, 10, 30, 60]]
score, rrf_k = max(results, key=lambda r: (r[0], r[1]))
best["rrf"] = {"k": rrf_k, "dev_mrr": round(score, 4)}
print(f"Híbrido (BM25+LSA, RRF): k={rrf_k} MRR dev={score:.4f}")

retriever = build(bm25_k1=k1, bm25_b=b, lsa_dims=dims, rrf_k=rrf_k)
gates = []
for ms, mc in itertools.product([0.05, 0.08, 0.1, 0.15], [0.4, 0.5, 0.6, 0.7]):
    g = gate_accuracy(retriever, dev_in, dev_oos, "hybrid", min_score=ms, min_coverage=mc)
    gates.append((g["balanced"], ms, mc, g))
gates.sort(key=lambda r: (-r[0], r[1], r[2]))
bal, ms, mc, g = gates[0]
best["gate"] = {"min_score": ms, "min_coverage": mc, **{k: round(v, 3) for k, v in g.items()}}
print(f"Filtro de relevância: min_score={ms} min_coverage={mc} -> {best['gate']}")

(ROOT / "eval" / "best_params.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
print("\nSalvo em eval/best_params.json")
