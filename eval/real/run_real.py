"""Avaliação de recuperação e de recusa no corpus real (docs_bcb/), com perguntas e evidências literais.

Protocolo: hiperparâmetros e limiares são escolhidos só no split `dev`; o split `test` é medido uma vez.
Uso: python eval/real/run_real.py   -> grava documentacao/RESULTADOS_CORPUS_REAL.md e eval/real/results.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rag_cambio.dense import e5_encoders, fastembed_encoder  # noqa: E402
from rag_cambio.ingest import build_chunks  # noqa: E402
from rag_cambio.metrics import bootstrap_ci, hit_at_k, ndcg_at_k, paired_bootstrap_diff, reciprocal_rank  # noqa: E402
from rag_cambio.rerank import fastembed_reranker  # noqa: E402
from rag_cambio.retriever import Retriever  # noqa: E402

QS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
CHUNKS = build_chunks(ROOT / "docs_bcb")
NORM = [" ".join(c.text.lower().split()) for c in CHUNKS]


def _cached(enc):
    memo: dict[str, np.ndarray] = {}

    def f(texts):
        miss = [t for t in texts if t not in memo]
        if miss:
            for t, v in zip(miss, enc(miss), strict=True):
                memo[t] = v
        return np.vstack([memo[t] for t in texts])

    return f


def relevant(q: dict) -> set[int]:
    ev = " ".join(q["evidence"].lower().split())
    return {i for i, t in enumerate(NORM) if ev in t}


def scores(retriever: Retriever, qs: list[dict], method: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"hit@1": [], "hit@3": [], "hit@5": [], "mrr": [], "ndcg@10": []}
    for q in qs:
        ranked = [i for i, _ in retriever.rank(q["question"], method, n=10)]
        rel = relevant(q)
        out["hit@1"].append(hit_at_k(ranked, rel, 1))
        out["hit@3"].append(hit_at_k(ranked, rel, 3))
        out["hit@5"].append(hit_at_k(ranked, rel, 5))
        out["mrr"].append(reciprocal_rank(ranked, rel, 10))
        out["ndcg@10"].append(ndcg_at_k(ranked, rel, 10))
    return out


def fmt(values: list[float]) -> str:
    m, lo, hi = bootstrap_ci(values)
    return f"{m:.3f} [{lo:.2f}–{hi:.2f}]"


def main() -> int:
    mini = _cached(fastembed_encoder())
    e5p, e5q = (_cached(f) for f in e5_encoders())
    rr = fastembed_reranker()
    e5 = dict(dense_encoder=e5p, dense_query_encoder=e5q, context_title=True)
    configs = {
        "BM25": dict(method="bm25"),
        "Híbrido BM25+LSA (padrão anterior)": dict(method="hybrid"),
        "Denso MiniLM (paráfrase)": dict(method="dense", dense_encoder=mini),
        "Denso e5-large + título": dict(method="dense", **e5),
        "Híbrido BM25+e5": dict(method="hybrid", hybrid_members=("bm25", "dense"), **e5),
        "e5-large + título + cross-encoder (congelado no dev)": dict(method="dense", reranker=rr, rerank_top=10, **e5),
    }
    result: dict = {"n_chunks": len(CHUNKS), "splits": {}}
    lines = [
        "# Avaliação no corpus real (Lei 14.286 e documentos do Banco Central)",
        "",
        f"Corpus: {len(CHUNKS)} trechos de 5 documentos públicos (`docs_bcb/`). Relevância = trechos que contêm a evidência literal da pergunta.",
        "IC 95% por bootstrap. Parâmetros escolhidos no dev; o teste é medido uma vez. Ver limitações no fim.",
        "",
    ]
    retrievers, timing = {}, {}
    for name, kw in configs.items():
        t = time.perf_counter()
        retrievers[name] = Retriever(CHUNKS, **kw)
        timing[name] = time.perf_counter() - t
    per_split: dict[str, dict[str, dict]] = {}
    for split in ("dev", "test", "test2"):
        qs = [q for q in QS if q["split"] == split and q["type"] == "in_scope"]
        per_split[split] = {}
        lines += [f"## {split} (n={len(qs)} perguntas)", "", "| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/pergunta |", "|---|---|---|---|---|---|---|"]
        for name, kw in configs.items():
            t = time.perf_counter()
            s = scores(retrievers[name], qs, kw["method"])
            ms = (time.perf_counter() - t) / len(qs) * 1000
            per_split[split][name] = s
            lines.append(f"| {name} | " + " | ".join(fmt(s[k]) for k in ("hit@1", "hit@3", "hit@5", "mrr", "ndcg@10")) + f" | {ms:.0f} |")
        base, best = "Híbrido BM25+LSA (padrão anterior)", "e5-large + título + cross-encoder (congelado no dev)"
        d = paired_bootstrap_diff(per_split[split][best]["mrr"], per_split[split][base]["mrr"])
        lines += ["", f"MRR ({best}) − ({base}): {d[0]:+.3f} [IC95 {d[1]:+.3f}, {d[2]:+.3f}]", ""]
        result["splits"][split] = {n: {k: float(np.mean(v)) for k, v in s.items()} for n, s in per_split[split].items()}

    # --- recusa de perguntas fora do escopo: limiar do score do cross-encoder escolhido no dev ---
    r = retrievers["e5-large + título + cross-encoder (congelado no dev)"]

    def top_score(q: dict) -> float:
        ranked = r.rank(q["question"], "dense", n=1)
        return ranked[0][1] if ranked else -99.0

    sc = {sp: {"in": [top_score(q) for q in QS if q["split"] == sp and q["type"] == "in_scope"],
               "oos": [top_score(q) for q in QS if q["split"] == sp and q["type"] == "out_of_scope"]} for sp in ("dev", "test", "test2")}
    grid = np.linspace(-12, 8, 201)

    def balanced(sp: str, t: float) -> tuple[float, float, float]:
        acc = float(np.mean([x >= t for x in sc[sp]["in"]]))
        ref = float(np.mean([x < t for x in sc[sp]["oos"]]))
        return (acc + ref) / 2, acc, ref

    best_t = max(grid, key=lambda t: (balanced("dev", t)[0], -abs(t)))
    lines += ["## Recusa de perguntas fora do escopo (filtro pelo score do cross-encoder)", "", f"Limiar escolhido no dev: **{best_t:.2f}**.", "", "| Split | Aceita no escopo | Recusa fora do escopo | Acurácia balanceada |", "|---|---|---|---|"]
    for sp in ("dev", "test", "test2"):
        b, a, rf = balanced(sp, best_t)
        n_in, n_out = len(sc[sp]["in"]), len(sc[sp]["oos"])
        lines.append(f"| {sp} | {a:.0%} (n={n_in}) | {rf:.0%} (n={n_out}) | {b:.0%} |")
        result.setdefault("gate", {})[sp] = {"accept": a, "refuse": rf, "balanced": b, "threshold": float(best_t)}
    held = {n: {k: per_split["test"][n][k] + per_split["test2"][n][k] for k in per_split["test"][n]} for n in configs}
    lines += ["", "## Teste combinado (test + test2, n=47)", "", "| Método | Hit@1 | Hit@5 | MRR |", "|---|---|---|---|"]
    for name in configs:
        lines.append(f"| {name} | " + " | ".join(fmt(held[name][k]) for k in ("hit@1", "hit@5", "mrr")) + " |")
    result["splits"]["test_combinado"] = {n: {k: float(np.mean(v)) for k, v in held[n].items()} for n in configs}
    lines += [
        "",
        "## Limitações",
        "",
        "- As perguntas foram escritas pelo autor lendo o texto (não por terceiros) e algumas reaproveitam o vocabulário do documento, o que favorece métodos lexicais.",
        "- O split `test` já tinha sido medido uma vez com a configuração anterior (BM25+LSA, MiniLM) antes de qualquer ajuste; `test2` foi escrito depois de congelar a configuração e é o mais limpo.",
        f"- Com {len(CHUNKS)} trechos e 70 perguntas, os intervalos de confiança são largos; diferenças pequenas entre métodos não são conclusivas.",
        "- O conjunto fora do escopo tem 24 perguntas no total; a recusa medida é uma estimativa grosseira.",
        "- A tabela acima mede só a recuperação; a geração está em `RESULTADOS_GERACAO.md` (`eval/real/run_generation.py`).",
        "",
    ]
    out = ROOT / "documentacao" / "RESULTADOS_CORPUS_REAL.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (Path(__file__).parent / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
