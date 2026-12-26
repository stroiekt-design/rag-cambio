"""Filtro de relevância: cobertura lexical (atual) vs. score do cross-encoder, com limiar escolhido SÓ no dev.

Grava documentacao/RESULTADOS_GATE.md. Uso: python eval/run_gate.py
"""

from __future__ import annotations

import numpy as np
from common import ROOT, build, load_questions, relevant_set

from rag_cambio.metrics import bootstrap_ci
from rag_cambio.rerank import DEFAULT_MODEL, fastembed_reranker


def top_scores(r, qs):
    out = []
    for q in qs:
        c = r.rank(q["question"], "hybrid", n=10)
        out.append(c[0][1] if c else -99.0)
    return np.array(out)


def lexical(r, qs):
    return np.array([bool(r.search(q["question"], k=4)) for q in qs])


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    rr = fastembed_reranker()
    r = build(method="hybrid", reranker=rr, rerank_top=10)
    data = {sp: (load_questions(sp, "in_scope"), load_questions(sp, "out_of_scope")) for sp in ("dev", "test")}
    sc = {sp: (top_scores(r, ins), top_scores(r, oo)) for sp, (ins, oo) in data.items()}
    lo_in, hi_oo = sc["dev"][0].min(), sc["dev"][1].max()
    tau = float((lo_in + hi_oo) / 2) if lo_in > hi_oo else float(np.percentile(sc["dev"][0], 5) / 2 + hi_oo / 2)
    r_plain = build(method="hybrid")
    lines = ["# Filtro de relevância: cobertura lexical vs. cross-encoder", "", f"Modelo: {DEFAULT_MODEL}. Limiar τ = {tau:.2f}, escolhido **só no dev** (ponto médio entre o maior score fora do escopo e o menor no escopo).", "",
             "| Conjunto | Filtro | Aceita no escopo | Recusa fora do escopo | Recusa difíceis |", "|---|---|---|---|---|"]
    for sp, (ins, oo) in data.items():
        hard = [i for i, q in enumerate(oo) if q.get("hard")]
        lex_in, lex_oo = lexical(r_plain, ins), lexical(r_plain, oo)
        ce_in, ce_oo = sc[sp][0] >= tau, sc[sp][1] >= tau
        for name, a, o in (("lexical (atual)", lex_in, lex_oo), ("cross-encoder", ce_in, ce_oo)):
            a_lo, a_hi = wilson(int(a.sum()), len(a))
            o_lo, o_hi = wilson(int((~o).sum()), len(o))
            h = f"{(~o[hard]).mean():.0%} ({len(hard)})" if hard else "-"
            lines.append(f"| {sp} (n={len(ins)}/{len(oo)}) | {name} | {a.mean():.0%} [{a_lo:.0%}–{a_hi:.0%}] | {(~o).mean():.0%} [{o_lo:.0%}–{o_hi:.0%}] | {h} |")
    # qualidade do ranking final aceito (teste)
    ins = data["test"][0]
    hit1 = [int(next(iter(r.rank(q["question"], "hybrid", n=1)), (None,))[0] in relevant_set(r.chunks, q)) for q in ins]
    hyb1 = [int(next(iter(r_plain.rank(q["question"], "hybrid", n=1)), (None,))[0] in relevant_set(r_plain.chunks, q)) for q in ins]
    m, lo, hi = bootstrap_ci(hit1)
    m2, lo2, hi2 = bootstrap_ci(hyb1)
    lines += ["", f"Hit@1 no teste (n={len(ins)}): híbrido {m2:.3f} [{lo2:.2f}–{hi2:.2f}] → com cross-encoder {m:.3f} [{lo:.2f}–{hi:.2f}]."]
    (ROOT / "documentacao" / "RESULTADOS_GATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("tau", tau)


if __name__ == "__main__":
    main()
