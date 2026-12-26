"""Dev only: e5 (com título) + cross-encoder, topo 10 vs 20."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from explore_dev import CHUNKS, cached, score  # noqa: E402

from rag_cambio.dense import e5_encoders  # noqa: E402
from rag_cambio.rerank import fastembed_reranker  # noqa: E402
from rag_cambio.retriever import Retriever  # noqa: E402

p, q = e5_encoders(); p, q = cached(p), cached(q)
rr = fastembed_reranker()
for top in (0, 5, 10, 20):
    t = time.perf_counter()
    r = Retriever(CHUNKS, method="dense", context_title=True, dense_encoder=p, dense_query_encoder=q, reranker=rr if top else None, rerank_top=top or 10)
    s = score(r, "dense")
    print(f"e5+título, rerank_top={top:2}: Hit@1 {s[0]:.3f} Hit@5 {s[1]:.3f} MRR {s[2]:.3f}  ({(time.perf_counter()-t)/23:.1f}s/q)", flush=True)
