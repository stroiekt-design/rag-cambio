# Avaliação no corpus real: como reproduzir

O texto do corpus não é versionado (ADR-2); as perguntas são geradas por script e validadas contra o corpus.

```bash
pip install -e ".[dense,ingest,dev]"
python scripts/build_corpus.py          # baixa as 5 fontes públicas, gera docs_bcb/ e corpus_manifest.json (requer poppler-utils)
python eval/real/make_questions.py      # gera eval/real/questions.json e confere cada evidência no corpus
python eval/real/run_real.py            # recuperação + recusa, grava documentacao/RESULTADOS_CORPUS_REAL.md
python eval/real/run_generation.py --retrieve && python eval/real/run_generation.py --generate   # geração com LLM local
```

Se o `sha256_md` gerado diferir do manifesto, a fonte mudou desde a medição e os números podem variar um pouco.
`explore_dev.py` e `explore_rerank_dev.py` usam só o split dev e documentam como a configuração foi escolhida.
