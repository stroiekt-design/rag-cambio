"""Exploração de configurações usando SOMENTE o split dev (o teste não é lido aqui)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_real import CHUNKS, QS, relevant  # noqa: E402

from rag_cambio.dense import e5_encoders, fastembed_encoder  # noqa: E402
from rag_cambio.metrics import hit_at_k, reciprocal_rank  # noqa: E402
from rag_cambio.retriever import Retriever  # noqa: E402

DEV = [q for q in QS if q["split"] == "dev" and q["type"] == "in_scope"]


def score(r: Retriever, method: str) -> tuple[float, float, float]:
    h1 = h5 = mrr = 0.0
    for q in DEV:
        ranked = [i for i, _ in r.rank(q["question"], method, n=10)]
        rel = relevant(q)
        h1 += hit_at_k(ranked, rel, 1)
        h5 += hit_at_k(ranked, rel, 5)
        mrr += reciprocal_rank(ranked, rel, 10)
    n = len(DEV)
    return h1 / n, h5 / n, mrr / n


def cached(enc):
    memo: dict[str, np.ndarray] = {}

    def f(texts):
        miss = [t for t in texts if t not in memo]
        if miss:
            for t, v in zip(miss, enc(miss), strict=True):
                memo[t] = v
        return np.vstack([memo[t] for t in texts])

    return f


def main() -> None:
    print("== BM25 (dev) ==")
    for ctx, k1, b in itertools.product((False, True), (0.9, 1.2, 1.5, 2.0), (0.4, 0.75, 0.9)):
        print(f"ctx={ctx!s:5} k1={k1} b={b}: Hit@1 {score(Retriever(CHUNKS, bm25_k1=k1, bm25_b=b, context_title=ctx), 'bm25')[0]:.3f} MRR {score(Retriever(CHUNKS, bm25_k1=k1, bm25_b=b, context_title=ctx), 'bm25')[2]:.3f}")
    print("== denso (dev) ==")
    mini = cached(fastembed_encoder())
    p, q = e5_encoders()
    p, q = cached(p), cached(q)
    for ctx in (False, True):
        for name, kw in {"MiniLM": dict(dense_encoder=mini), "e5-large": dict(dense_encoder=p, dense_query_encoder=q)}.items():
            r = Retriever(CHUNKS, method="dense", context_title=ctx, **kw)
            print(f"ctx={ctx!s:5} {name:9}: Hit@1/Hit@5/MRR = {score(r, 'dense')[0]:.3f}/{score(r, 'dense')[1]:.3f}/{score(r, 'dense')[2]:.3f}")
    print("== híbridos com e5 (dev) ==")
    for ctx in (False, True):
        for members in (("bm25", "dense"), ("bm25", "tfidf", "dense")):
            r = Retriever(CHUNKS, method="hybrid", hybrid_members=members, context_title=ctx, dense_encoder=p, dense_query_encoder=q)
            s = score(r, "hybrid")
            print(f"ctx={ctx!s:5} {'+'.join(members):18}: Hit@1 {s[0]:.3f} Hit@5 {s[1]:.3f} MRR {s[2]:.3f}")


if __name__ == "__main__":
    main()
