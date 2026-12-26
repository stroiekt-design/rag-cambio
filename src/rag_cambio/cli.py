"""Linha de comando: `python -m rag_cambio.cli "Como é calculada a PTAX?"`."""

from __future__ import annotations

import argparse

from .pipeline import RagPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pergunte algo sobre o mercado de câmbio.")
    parser.add_argument("pergunta", help="pergunta em português")
    parser.add_argument("--docs", default="docs", help="pasta com os documentos (.md/.txt/.html/.pdf)")
    parser.add_argument("-r", "--recursivo", action="store_true", help="incluir subpastas")
    parser.add_argument("-k", type=int, default=4, help="quantos trechos recuperar")
    parser.add_argument("--metodo", default="hybrid", choices=["tfidf", "bm25", "lsa", "hybrid"], help="método de busca")
    parser.add_argument("--mmr", type=float, default=None, help="lambda do MMR (0-1) para diversificar os trechos")
    args = parser.parse_args(argv)

    answer = RagPipeline(args.docs, recursive=args.recursivo, k=args.k, method=args.metodo, mmr_lambda=args.mmr).ask(args.pergunta)
    print(f"[modo: {answer.mode}]\n")
    print(answer.text)
    if answer.citations:
        print("\nFontes:")
        for c in answer.citations:
            print(f"  [{c.number}] {c.source} — {c.section} (score {c.score})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
