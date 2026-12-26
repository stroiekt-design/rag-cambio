"""Avaliação ponta a ponta (pergunta -> resposta) do pipeline completo.

Sempre mede: recuperação (hit@k, MRR) e recusa de perguntas fora do escopo no conjunto de teste.
Com ANTHROPIC_API_KEY, também mede, para a resposta escrita pelo Claude:
  - palavras-chave esperadas, presença e validade das citações [n], ancoragem lexical (groundedness)
  - fidelidade avaliada por um juiz LLM (--judge)

Uso: python eval/run_eval.py [--split test] [--judge]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import DOCS, ROOT, load_questions, relevant_set

from rag_cambio.llm import judge_faithfulness
from rag_cambio.metrics import bootstrap_ci, citation_validity, groundedness
from rag_cambio.pipeline import RagPipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--judge", action="store_true", help="usa um juiz LLM para avaliar fidelidade")
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    pipeline = RagPipeline(DOCS, k=args.k)
    llm = pipeline.generator.mode == "claude"
    in_scope, oos = load_questions(args.split, "in_scope"), load_questions(args.split, "out_of_scope")

    rows = []
    for q in in_scope:
        hits = pipeline.retrieve(q["question"])
        rel = relevant_set(pipeline.retriever.chunks, q)
        ids = [h.chunk.id for h in hits]
        row = {"id": q["id"], "answered": bool(hits), "hit": any(i in rel for i in ids)}
        if llm and hits:
            answer = pipeline.ask(q["question"])
            texts = [h.chunk.text for h in hits]
            row.update(
                keywords=all(k.lower() in answer.text.lower() for k in q["keywords"]),
                citation_ok=citation_validity(answer.text, len(hits)),
                grounded=groundedness(answer.text, texts),
            )
            if args.judge:
                row["judge"] = judge_faithfulness(pipeline.generator.client, q["question"], answer.text, hits).get("fiel")
        rows.append(row)

    refused_ok = [pipeline.ask(q["question"]).refused for q in oos]
    result = {
        "split": args.split,
        "mode": pipeline.generator.mode,
        "answered_in_scope": float(np.mean([r["answered"] for r in rows])),
        "hit_at_k_com_filtro": float(np.mean([r["hit"] for r in rows])),
        "refusal_oos": float(np.mean(refused_ok)),
    }
    if llm:
        for key in ("keywords", "citation_ok", "grounded"):
            vals = [float(r[key]) for r in rows if key in r]
            result[key] = bootstrap_ci(vals)[0] if vals else None
        if args.judge:
            judged = [r["judge"] for r in rows if r.get("judge") is not None]
            result["judge_faithful"] = float(np.mean(judged)) if judged else None

    print(json.dumps(result, indent=2, ensure_ascii=False))
    (ROOT / "eval" / "last_results.json").write_text(json.dumps({**result, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
