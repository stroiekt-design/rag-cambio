"""Ablação do reranqueador cross-encoder (dev e test) sobre o híbrido BM25+LSA. Grava documentacao/RESULTADOS_RERANK.md."""

from __future__ import annotations

import time

from common import ROOT, build, load_questions, retrieval_scores

from rag_cambio.metrics import bootstrap_ci, paired_bootstrap_diff
from rag_cambio.rerank import DEFAULT_MODEL, fastembed_reranker

rr = fastembed_reranker()
CONFIGS = {"Híbrido BM25+LSA (atual)": {}, f"+ reranker {DEFAULT_MODEL.split('/')[-1]} (top 10)": {"reranker": rr, "rerank_top": 10}}


def main() -> None:
    lines = ["# Ablação com reranqueador cross-encoder", "", f"Modelo: {DEFAULT_MODEL} (fastembed/ONNX). IC 95% bootstrap.", ""]
    for split in ("dev", "test"):
        qs = load_questions(split, "in_scope")
        res, secs = {}, {}
        for name, kw in CONFIGS.items():
            t = time.perf_counter()
            res[name] = retrieval_scores(build(method="hybrid", **kw), qs, "hybrid")
            secs[name] = (time.perf_counter() - t) / len(qs)
        lines += [f"## {split} (n={len(qs)})", "", "| Método | Hit@1 | Hit@3 | MRR | nDCG@10 | s/pergunta |", "|---|---|---|---|---|---|"]
        for name, r in res.items():
            cells = []
            for k in ("hit@1", "hit@3", "mrr", "ndcg@10"):
                mean, lo, hi = bootstrap_ci(r[k])
                cells.append(f"{mean:.3f} [{lo:.2f}–{hi:.2f}]")
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {secs[name]:.2f} |")
        names = list(CONFIGS)
        lines.append(f"\nMRR reranker − atual: {paired_bootstrap_diff(res[names[1]]['mrr'], res[names[0]]['mrr'])}\n")
    (ROOT / "documentacao" / "RESULTADOS_RERANK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
