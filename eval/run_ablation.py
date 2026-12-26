"""Ablação dos métodos de busca com intervalos de confiança (bootstrap) e análise de erros.

Os hiperparâmetros foram ajustados no conjunto dev (`eval/tune.py`); o conjunto de teste é usado
apenas aqui, para relatar os números finais.

Uso: python eval/run_ablation.py   # gera documentacao/RESULTADOS.md e eval/ablation_results.json
"""

from __future__ import annotations

import json

from common import ROOT, build, gate_accuracy, load_questions, retrieval_scores, timed

from rag_cambio.metrics import bootstrap_ci, paired_bootstrap_diff

CONFIGS = {
    "TF-IDF (baseline original)": ("tfidf", {}),
    "BM25 (k1=1,5, b=0,75)": ("bm25", {"bm25_k1": 1.5, "bm25_b": 0.75}),
    "BM25 (ajustado)": ("bm25", {}),
    "LSA (ajustado)": ("lsa", {}),
    "Híbrido BM25+LSA (RRF)": ("hybrid", {}),
    "Híbrido BM25+TF-IDF+LSA (RRF)": ("hybrid", {"hybrid_members": ("bm25", "tfidf", "lsa")}),
}
METRICS = ["hit@1", "hit@3", "hit@5", "mrr", "ndcg@10"]


def fmt(values: list[float]) -> str:
    m, lo, hi = bootstrap_ci(values)
    return f"{m:.3f} [{lo:.2f}–{hi:.2f}]"


def main() -> None:
    out: dict = {"configs": {}, "n": {}}
    lines: list[str] = []
    for split in ("dev", "test"):
        in_scope = load_questions(split, "in_scope")
        out["n"][split] = len(in_scope)
        lines += [f"### Conjunto {split} (n = {len(in_scope)} perguntas no escopo)", "",
                  "| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/consulta |", "|---|---|---|---|---|---|---|"]
        per_config = {}
        for name, (method, kw) in CONFIGS.items():
            retriever = build(**kw)
            scores = retrieval_scores(retriever, in_scope, method)
            _, seconds = timed(lambda: [retriever.rank(q["question"], method) for q in in_scope])
            per_config[name] = scores
            out["configs"].setdefault(name, {})[split] = {m: bootstrap_ci(scores[m])[0] for m in METRICS}
            lines.append(f"| {name} | " + " | ".join(fmt(scores[m]) for m in METRICS) + f" | {1000 * seconds / len(in_scope):.2f} |")
        lines.append("")
        if split == "test":
            hybrid = per_config["Híbrido BM25+LSA (RRF)"]
            lines += ["**Diferença pareada do híbrido (BM25+LSA) no teste, MRR (IC 95%)**", ""]
            for other in ("TF-IDF (baseline original)", "BM25 (ajustado)", "LSA (ajustado)"):
                d, lo, hi = paired_bootstrap_diff(hybrid["mrr"], per_config[other]["mrr"])
                verdict = "intervalo exclui 0" if lo > 0 or hi < 0 else "intervalo inclui 0, sem evidência de diferença"
                lines.append(f"- vs {other}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] — {verdict}")
            lines.append("")

    # Filtro de relevância (recusa), por conjunto
    retriever = build()
    lines += ["### Filtro de relevância (recusa de perguntas fora do escopo)", "",
              "| Conjunto | Aceita no escopo | Recusa fora do escopo (todas) | Recusa fora do escopo (difíceis) |", "|---|---|---|---|"]
    for split in ("dev", "test"):
        ins, oos = load_questions(split, "in_scope"), load_questions(split, "out_of_scope")
        hard = [q for q in oos if q.get("hard")]
        g = gate_accuracy(retriever, ins, oos, "hybrid")
        gh = gate_accuracy(retriever, ins, hard, "hybrid")
        out.setdefault("gate", {})[split] = {"accept": g["accept_in_scope"], "refuse": g["refuse_oos"], "refuse_hard": gh["refuse_oos"]}
        lines.append(f"| {split} (n={len(ins)} / {len(oos)} / {len(hard)}) | {g['accept_in_scope']:.0%} | {g['refuse_oos']:.0%} | {gh['refuse_oos']:.0%} |")
    lines.append("")

    # Análise de erros no teste
    lines += ["### Análise de erros (híbrido BM25+LSA, conjunto de teste)", ""]
    errors = []
    for q in load_questions("test", "in_scope"):
        ranked = [i for i, _ in retriever.rank(q["question"], "hybrid")]
        rel = {i for i, c in enumerate(retriever.chunks) if (c.source, c.section) == (q["source"], q["section"])}
        pos = next((p for p, i in enumerate(ranked, 1) if i in rel), None)
        if pos != 1:
            top = retriever.chunks[ranked[0]] if ranked else None
            errors.append(f"- “{q['question']}” → esperado *{q['section']}* na posição {pos or '>10'}; topo: *{top.section if top else '—'}* ({top.source if top else '—'})")
    lines += errors or ["- nenhuma pergunta com a seção esperada fora da 1ª posição"]
    lines.append("")
    lines += ["Perguntas fora do escopo que **passam** pelo filtro (falsos aceites) no conjunto dev e teste:", ""]
    leaks = [q["question"] for q in load_questions(None, "out_of_scope") if retriever.search(q["question"])]
    lines += [f"- “{q}”" for q in leaks] or ["- nenhuma"]

    text = "\n".join(lines)
    (ROOT / "documentacao" / "RESULTADOS.md").write_text(
        "# Resultados da avaliação\n\n"
        "Gerado por `python eval/run_ablation.py`. Intervalos entre colchetes: IC 95% por bootstrap sobre as perguntas "
        "(2000 reamostragens). Hiperparâmetros ajustados no dev (`eval/tune.py`); o teste só entra aqui.\n\n" + text + "\n",
        encoding="utf-8",
    )
    (ROOT / "eval" / "ablation_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
