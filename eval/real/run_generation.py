"""Avalia a geração (resposta + citações + recusa) com um LLM local sobre os trechos que o pipeline congelado recupera.

Duas fases, para caber na memória (e5 + cross-encoder; depois o LLM):
  python eval/real/run_generation.py --retrieve    # grava eval/real/hits_cache.json
  python eval/real/run_generation.py --generate    # carrega o LLM local e grava eval/real/results_generation.json
  python eval/real/run_generation.py --generate --gemini   # igual, com o Gemini (grava results_generation_gemini.json)
Métricas (só split test e test2): resposta correta (a chave esperada aparece), citação válida, ancoragem lexical e
recusa correta fora do escopo. Os resultados valem para o modelo local usado, NÃO para um LLM de fronteira.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

KEYS = {  # resposta curta esperada (qualquer uma das alternativas), escrita a partir da evidência
    "r06": ["10.000", "10 mil"], "r08": ["auditor"], "r20": ["100%", "100 por cento"], "r22": ["180"], "r24": ["100 mil", "100.000"],
    "r26": ["12 de maio"], "r30": ["200"], "r32": ["2008"], "r34": ["1988"], "r36": ["10 mil", "10.000"], "r40": ["84"], "r46": ["38"],
    "h04": ["tributos", "tarifas"], "h09": ["saldo"], "h10": ["360", "trezentos e sessenta"], "h15": ["30 minutos", "trinta minutos"],
    "h19": ["1 milhão"], "h20": ["100 mil"], "h21": ["76"], "h22": ["91"], "h24": ["180"],
}
CACHE = HERE / "hits_cache.json"


def retrieve() -> None:
    from rag_cambio.rerank import corpus_real_pipeline

    pipe = corpus_real_pipeline(generator=None, k=4)
    qs = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    qs = [q for q in qs if q["split"] in ("test", "test2")]
    out = {}
    for q in qs:
        hits = pipe.retrieve(q["question"])
        out[q["id"]] = [{"id": h.chunk.id, "source": h.chunk.source, "section": h.chunk.section, "text": h.chunk.text, "title": h.chunk.title, "score": h.score} for h in hits]
    CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} perguntas; com contexto: {sum(bool(v) for v in out.values())}")


def generate(gemini: bool = False) -> None:
    from rag_cambio.ingest import Chunk
    from rag_cambio.llm import NOT_FOUND_MARKER, GeminiGenerator, LocalGenerator
    from rag_cambio.metrics import bootstrap_ci, citation_validity, groundedness
    from rag_cambio.retriever import Hit

    qs = {q["id"]: q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))}
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    gen = GeminiGenerator() if gemini else LocalGenerator()
    out_name = "results_generation_gemini.json" if gemini else "results_generation.json"
    rows = []
    for qid, hits_raw in cache.items():
        q = qs[qid]
        row = {"id": qid, "type": q["type"], "gate_accepted": bool(hits_raw)}
        if hits_raw:
            hits = [Hit(Chunk(h["id"], h["source"], h["section"], h["text"], h["title"]), h["score"], 1.0, h["score"]) for h in hits_raw]
            t = time.perf_counter()
            text = gen.generate(q["question"], hits)
            row.update(seconds=round(time.perf_counter() - t, 1), answer=text, refused_by_llm=NOT_FOUND_MARKER in text)
            if q["type"] == "in_scope" and not row["refused_by_llm"]:
                row["citation_ok"] = citation_validity(text, len(hits))
                row["grounded"] = groundedness(text, [h["text"] for h in hits_raw])
            if qid in KEYS:
                row["key_ok"] = (not row["refused_by_llm"]) and any(k.lower() in text.lower() for k in KEYS[qid])
        rows.append(row)
        print(qid, row.get("seconds"), (row.get("answer") or "")[:90].replace("\n", " "), flush=True)

    inn = [r for r in rows if r["type"] == "in_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    keyed = [r for r in inn if "key_ok" in r]
    summary = {
        "modelo": gen.model if gemini else gen.model.config._name_or_path,
        "n_in_scope": len(inn), "n_out_of_scope": len(oos), "n_com_chave": len(keyed),
        "resposta_correta_com_chave": bootstrap_ci([float(r["key_ok"]) for r in keyed]) if keyed else None,
        "recuperou_contexto_no_escopo": float(np.mean([r["gate_accepted"] for r in inn])),
        "citacao_valida": float(np.mean([r["citation_ok"] for r in inn if "citation_ok" in r])),
        "ancoragem": float(np.mean([r["grounded"] for r in inn if "grounded" in r])),
        "recusa_correta_fora_do_escopo": float(np.mean([(not r["gate_accepted"]) or r.get("refused_by_llm", False) for r in oos])),
        "segundos_por_resposta": float(np.mean([r["seconds"] for r in rows if "seconds" in r])),
    }
    (HERE / out_name).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieve", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--gemini", action="store_true", help="gera com o Gemini (GEMINI_API_KEY) em vez do modelo local")
    a = ap.parse_args()
    if a.retrieve:
        retrieve()
    if a.generate:
        generate(a.gemini)
