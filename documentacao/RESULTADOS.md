# Resultados da avaliação

Gerado por `python eval/run_ablation.py`. Intervalos entre colchetes: IC 95% por bootstrap sobre as perguntas (2000 reamostragens). Hiperparâmetros ajustados no dev (`eval/tune.py`); o teste só entra aqui.

### Conjunto dev (n = 32 perguntas no escopo)

| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/consulta |
|---|---|---|---|---|---|---|
| TF-IDF (baseline original) | 0.906 [0.78–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 0.948 [0.89–1.00] | 0.961 [0.91–1.00] | 0.39 |
| BM25 (k1=1,5, b=0,75) | 0.812 [0.69–0.94] | 0.969 [0.91–1.00] | 0.969 [0.91–1.00] | 0.891 [0.81–0.96] | 0.918 [0.85–0.97] | 0.14 |
| BM25 (ajustado) | 0.875 [0.75–0.97] | 0.969 [0.91–1.00] | 1.000 [1.00–1.00] | 0.924 [0.85–0.98] | 0.944 [0.89–0.99] | 0.14 |
| LSA (ajustado) | 0.969 [0.91–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 0.984 [0.95–1.00] | 0.988 [0.97–1.00] | 0.47 |
| Híbrido BM25+LSA (RRF) | 0.969 [0.91–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 0.984 [0.95–1.00] | 0.988 [0.97–1.00] | 0.68 |
| Híbrido BM25+TF-IDF+LSA (RRF) | 0.906 [0.78–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 0.953 [0.89–1.00] | 0.965 [0.92–1.00] | 1.14 |

### Conjunto test (n = 65 perguntas no escopo)

| Método | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/consulta |
|---|---|---|---|---|---|---|
| TF-IDF (baseline original) | 0.738 [0.63–0.83] | 0.908 [0.83–0.97] | 0.923 [0.86–0.98] | 0.827 [0.75–0.89] | 0.862 [0.80–0.92] | 0.62 |
| BM25 (k1=1,5, b=0,75) | 0.800 [0.69–0.89] | 0.908 [0.83–0.97] | 0.938 [0.88–0.98] | 0.860 [0.78–0.92] | 0.886 [0.82–0.94] | 0.21 |
| BM25 (ajustado) | 0.800 [0.69–0.89] | 0.892 [0.82–0.95] | 0.938 [0.88–0.98] | 0.857 [0.78–0.92] | 0.884 [0.82–0.94] | 0.31 |
| LSA (ajustado) | 0.662 [0.55–0.77] | 0.862 [0.77–0.94] | 0.892 [0.82–0.95] | 0.770 [0.69–0.85] | 0.819 [0.75–0.88] | 0.54 |
| Híbrido BM25+LSA (RRF) | 0.785 [0.68–0.88] | 0.892 [0.82–0.95] | 0.908 [0.83–0.97] | 0.849 [0.77–0.92] | 0.875 [0.81–0.93] | 0.91 |
| Híbrido BM25+TF-IDF+LSA (RRF) | 0.769 [0.66–0.86] | 0.892 [0.82–0.95] | 0.923 [0.86–0.98] | 0.840 [0.76–0.91] | 0.868 [0.80–0.93] | 1.42 |

**Diferença pareada do híbrido (BM25+LSA) no teste, MRR (IC 95%)**

- vs TF-IDF (baseline original): +0.022 [-0.010, +0.059] — intervalo inclui 0, sem evidência de diferença
- vs BM25 (ajustado): -0.008 [-0.027, +0.005] — intervalo inclui 0, sem evidência de diferença
- vs LSA (ajustado): +0.079 [+0.036, +0.129] — intervalo exclui 0

### Filtro de relevância (recusa de perguntas fora do escopo)

| Conjunto | Aceita no escopo | Recusa fora do escopo (todas) | Recusa fora do escopo (difíceis) |
|---|---|---|---|
| dev (n=32 / 7 / 3) | 88% | 100% | 100% |
| test (n=65 / 15 / 8) | 57% | 93% | 88% |

### Análise de erros (híbrido BM25+LSA, conjunto de teste)

- “Como a instituição ganha dinheiro entre comprar e vender moeda?” → esperado *Cotação de compra e cotação de venda* na posição 2; topo: *Posição cambial* (12_mesa_de_operacoes.md)
- “O spread sobe quando o mercado está muito instável?” → esperado *Fatores que influenciam o spread* na posição 2; topo: *Precificação em tempo real* (12_mesa_de_operacoes.md)
- “Que papéis o cliente pode ter que apresentar, como invoice?” → esperado *Documentos comuns* na posição 2; topo: *Precificação para correspondentes* (04_correspondentes_cambiais.md)
- “Que tipos de empresas podem fazer câmbio legalmente?” → esperado *Instituições autorizadas* na posição >10; topo: *Lei do novo marco cambial* (06_marco_legal_do_cambio.md)
- “Que sinais fazem uma operação ser considerada suspeita?” → esperado *Monitoramento de operações* na posição 2; topo: *Comunicação de operações suspeitas* (13_compliance_em_cambio.md)
- “Quantos reais preciso para ter um dólar e como isso se chama?” → esperado *O que é câmbio* na posição 5; topo: *Importador* (11_importadores_e_exportadores.md)
- “Por que o banco paga menos por um dólar do que cobra para vender?” → esperado *Cotação de compra e cotação de venda* na posição >10; topo: *Posição cambial* (12_mesa_de_operacoes.md)
- “Qual é a diferença entre o preço dado ao cliente e o preço de mercado, que dá lucro ao banco?” → esperado *O que é spread cambial* na posição 6; topo: *Ajuste diário* (08_mercado_futuro_de_dolar.md)
- “Além da taxa e do spread, o que mais entra no custo total da operação?” → esperado *O que compõe o preço final* na posição 6; topo: *O que é spread cambial* (03_spread_e_precificacao.md)
- “Qualquer empresa pode fazer câmbio ou só as autorizadas pelo BC?” → esperado *Instituições autorizadas* na posição 2; topo: *Quem é o correspondente cambial* (04_correspondentes_cambiais.md)
- “Qual a desvantagem de se proteger: abre mão de ganhar se a moeda andar a favor?” → esperado *O que é hedge* na posição 2; topo: *Posição cambial* (12_mesa_de_operacoes.md)
- “De onde vem a taxa de um negócio com data futura combinada hoje?” → esperado *Câmbio a termo* na posição 6; topo: *Instrumentos de hedge* (07_risco_cambial_e_hedge.md)
- “Quais perfis operam no mercado futuro e com que finalidade?” → esperado *Quem usa* na posição >10; topo: *O que compõe o preço final* (03_spread_e_precificacao.md)
- “Por quanto tempo vale uma cotação passada a um cliente?” → esperado *Precificação em tempo real* na posição 2; topo: *Cotação de compra e cotação de venda* (01_mercado_de_cambio_basico.md)

Perguntas fora do escopo que **passam** pelo filtro (falsos aceites) no conjunto dev e teste:

- “Qual a cotação do dólar hoje?”
