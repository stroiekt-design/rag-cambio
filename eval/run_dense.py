"""Ablação com busca densa multilíngue (opcional): dev e test, com IC bootstrap e diferença pareada.

Uso: python eval/run_dense.py   (precisa de `pip install fastembed` e acesso ao Hugging Face na 1ª execução)
Grava documentacao/RESULTADOS_DENSO.md
"""

from __future__ import annotations

from common import ROOT, build, load_questions, retrieval_scores

from rag_cambio.dense import fastembed_encoder
from rag_cambio.metrics import bootstrap_ci, paired_bootstrap_diff

enc = fastembed_encoder()
CONFIGS = {
    "Híbrido BM25+LSA (atual)": ("hybrid", {}),
    "Denso multilíngue": ("dense", {"dense_encoder": enc}),
    "Híbrido BM25+LSA+Denso (RRF)": ("hybrid", {"hybrid_members": ("bm25", "lsa", "dense"), "dense_encoder": enc}),
}


def main() -> None:
    lines = ["# Ablação com busca densa", "", "Modelo: paraphrase-multilingual-MiniLM-L12-v2 (via fastembed). IC 95% bootstrap.", ""]
    for split in ("dev", "test"):
        qs = load_questions(split, "in_scope")
        res = {name: retrieval_scores(build(method=m, **kw), qs, m) for name, (m, kw) in CONFIGS.items()}
        lines += [f"## {split} (n={len(qs)})", "", "| Método | Hit@1 | Hit@3 | MRR | nDCG@10 |", "|---|---|---|---|---|"]
        for name, r in res.items():
            cells = []
            for k in ("hit@1", "hit@3", "mrr", "ndcg@10"):
                mean, lo, hi = bootstrap_ci(r[k])
                cells.append(f"{mean:.3f} [{lo:.2f}–{hi:.2f}]")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        base = res["Híbrido BM25+LSA (atual)"]["mrr"]
        for name in list(CONFIGS)[1:]:
            d = paired_bootstrap_diff(res[name]["mrr"], base)
            lines.append(f"\nMRR {name} − atual: {d}")
        lines.append("")
    (ROOT / "documentacao" / "RESULTADOS_DENSO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
