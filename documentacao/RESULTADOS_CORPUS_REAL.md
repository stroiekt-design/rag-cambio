# Avaliação no corpus real (Lei 14.286 e documentos do Banco Central)

Corpus: 403 trechos de 5 documentos públicos (`docs_bcb/`). Relevância = trechos que contêm a evidência literal da pergunta.
IC 95% por bootstrap. Parâmetros escolhidos no dev; o teste é medido uma vez. Ver limitações no fim.

## dev (n=23 perguntas)

| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/pergunta |
|---|---|---|---|---|---|---|
| BM25 | 0.348 [0.17–0.52] | 0.435 [0.26–0.61] | 0.609 [0.39–0.83] | 0.460 [0.30–0.62] | 0.552 [0.41–0.69] | 1 |
| Híbrido BM25+LSA (padrão anterior) | 0.130 [0.00–0.26] | 0.304 [0.13–0.48] | 0.522 [0.30–0.74] | 0.283 [0.16–0.42] | 0.380 [0.25–0.52] | 2 |
| Denso MiniLM (paráfrase) | 0.174 [0.04–0.35] | 0.304 [0.13–0.52] | 0.304 [0.13–0.52] | 0.254 [0.12–0.41] | 0.289 [0.16–0.45] | 58 |
| Denso e5-large + título | 0.565 [0.39–0.78] | 0.870 [0.70–1.00] | 0.957 [0.87–1.00] | 0.715 [0.57–0.86] | 0.769 [0.65–0.88] | 100 |
| Híbrido BM25+e5 | 0.522 [0.30–0.70] | 0.783 [0.61–0.91] | 0.913 [0.78–1.00] | 0.661 [0.51–0.80] | 0.722 [0.59–0.84] | 1 |
| e5-large + título + cross-encoder (congelado no dev) | 0.696 [0.52–0.87] | 0.870 [0.74–1.00] | 0.957 [0.87–1.00] | 0.793 [0.65–0.91] | 0.833 [0.71–0.93] | 1293 |

MRR (e5-large + título + cross-encoder (congelado no dev)) − (Híbrido BM25+LSA (padrão anterior)): +0.510 [IC95 +0.345, +0.669]

## test (n=23 perguntas)

| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/pergunta |
|---|---|---|---|---|---|---|
| BM25 | 0.304 [0.13–0.48] | 0.696 [0.52–0.87] | 0.696 [0.52–0.87] | 0.497 [0.35–0.65] | 0.568 [0.43–0.70] | 1 |
| Híbrido BM25+LSA (padrão anterior) | 0.261 [0.09–0.43] | 0.391 [0.22–0.57] | 0.609 [0.43–0.78] | 0.381 [0.23–0.54] | 0.472 [0.33–0.62] | 2 |
| Denso MiniLM (paráfrase) | 0.217 [0.09–0.39] | 0.391 [0.22–0.61] | 0.435 [0.22–0.65] | 0.324 [0.18–0.49] | 0.379 [0.24–0.53] | 58 |
| Denso e5-large + título | 0.522 [0.30–0.74] | 0.739 [0.57–0.91] | 0.913 [0.78–1.00] | 0.661 [0.51–0.81] | 0.706 [0.59–0.82] | 104 |
| Híbrido BM25+e5 | 0.652 [0.43–0.83] | 0.783 [0.61–0.96] | 0.870 [0.74–1.00] | 0.722 [0.56–0.87] | 0.744 [0.61–0.87] | 2 |
| e5-large + título + cross-encoder (congelado no dev) | 0.609 [0.39–0.78] | 0.913 [0.78–1.00] | 0.957 [0.87–1.00] | 0.748 [0.61–0.88] | 0.784 [0.66–0.89] | 1735 |

MRR (e5-large + título + cross-encoder (congelado no dev)) − (Híbrido BM25+LSA (padrão anterior)): +0.367 [IC95 +0.238, +0.502]

## test2 (n=24 perguntas)

| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/pergunta |
|---|---|---|---|---|---|---|
| BM25 | 0.458 [0.25–0.67] | 0.625 [0.42–0.79] | 0.833 [0.67–0.96] | 0.599 [0.44–0.75] | 0.670 [0.53–0.80] | 1 |
| Híbrido BM25+LSA (padrão anterior) | 0.208 [0.04–0.38] | 0.375 [0.17–0.58] | 0.708 [0.54–0.88] | 0.398 [0.27–0.54] | 0.511 [0.40–0.63] | 4 |
| Denso MiniLM (paráfrase) | 0.458 [0.25–0.67] | 0.667 [0.46–0.83] | 0.750 [0.58–0.92] | 0.601 [0.45–0.76] | 0.626 [0.48–0.76] | 92 |
| Denso e5-large + título | 0.583 [0.38–0.79] | 0.792 [0.62–0.92] | 0.917 [0.79–1.00] | 0.701 [0.55–0.84] | 0.748 [0.62–0.86] | 117 |
| Híbrido BM25+e5 | 0.625 [0.42–0.79] | 0.833 [0.67–0.96] | 0.958 [0.88–1.00] | 0.742 [0.59–0.87] | 0.778 [0.66–0.88] | 1 |
| e5-large + título + cross-encoder (congelado no dev) | 0.750 [0.58–0.92] | 0.917 [0.79–1.00] | 0.917 [0.79–1.00] | 0.840 [0.72–0.94] | 0.855 [0.74–0.94] | 1581 |

MRR (e5-large + título + cross-encoder (congelado no dev)) − (Híbrido BM25+LSA (padrão anterior)): +0.442 [IC95 +0.284, +0.593]

## Recusa de perguntas fora do escopo (filtro pelo score do cross-encoder)

Limiar escolhido no dev: **-2.10**.

| Split | Aceita no escopo | Recusa fora do escopo | Acurácia balanceada |
|---|---|---|---|
| dev | 100% (n=23) | 100% (n=8) | 100% |
| test | 96% (n=23) | 88% (n=8) | 92% |
| test2 | 100% (n=24) | 75% (n=8) | 88% |

## Teste combinado (test + test2, n=47)

| Método | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| BM25 | 0.383 [0.23–0.51] | 0.766 [0.64–0.87] | 0.549 [0.44–0.66] |
| Híbrido BM25+LSA (padrão anterior) | 0.234 [0.13–0.34] | 0.660 [0.53–0.79] | 0.390 [0.29–0.49] |
| Denso MiniLM (paráfrase) | 0.340 [0.21–0.47] | 0.596 [0.45–0.74] | 0.465 [0.35–0.58] |
| Denso e5-large + título | 0.553 [0.40–0.68] | 0.915 [0.83–0.98] | 0.681 [0.58–0.78] |
| Híbrido BM25+e5 | 0.638 [0.51–0.77] | 0.915 [0.83–0.98] | 0.732 [0.62–0.83] |
| e5-large + título + cross-encoder (congelado no dev) | 0.681 [0.53–0.81] | 0.936 [0.85–1.00] | 0.795 [0.70–0.88] |

## Limitações

- As perguntas foram escritas pelo autor lendo o texto (não por terceiros) e algumas reaproveitam o vocabulário do documento, o que favorece métodos lexicais.
- O split `test` já tinha sido medido uma vez com a configuração anterior (BM25+LSA, MiniLM) antes de qualquer ajuste; `test2` foi escrito depois de congelar a configuração e é o mais limpo.
- Com 403 trechos e 70 perguntas, os intervalos de confiança são largos; diferenças pequenas entre métodos não são conclusivas.
- O conjunto fora do escopo tem 24 perguntas no total; a recusa medida é uma estimativa grosseira.
- A tabela acima mede só a recuperação; a geração está em `RESULTADOS_GERACAO.md`.
