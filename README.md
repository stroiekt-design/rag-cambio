# 💱 RAG Câmbio — recuperação híbrida com citação de fonte e avaliação rigorosa

[![CI](https://github.com/stroiekt-design/rag-cambio/actions/workflows/ci.yml/badge.svg)](https://github.com/stroiekt-design/rag-cambio/actions)

## ⚡ Em 30 segundos

- **Problema:** assistentes de IA inventam respostas. Este sistema responde **só com base em documentos**, cita a fonte e **recusa** o que não está na base.
- **Medido em documentos reais:** 403 trechos de normas públicas do Banco Central e da Lei 14.286/2021. Em 47 perguntas separadas (nunca usadas para ajustar nada), o trecho certo fica em 1º lugar em **68%** (Hit@1 0,68) e entre os 5 primeiros em **94%**, contra 23% e 66% do perfil anterior (BM25 + LSA). A melhora vem de embeddings e5, do título no índice e de um cross-encoder, e é estatisticamente significativa (diferença pareada de MRR +0,44, IC95% não cruza zero).
- **Geração, sem chave de API:** com um LLM local de 1,5 B, 86% das respostas objetivas saem corretas (18 de 21) e 94% das perguntas fora do escopo são recusadas. O modelo cita no formato pedido em só 16% das respostas: é o ponto fraco a resolver com um modelo maior.
- **Geração com um modelo maior (Gemini 3.1 Flash Lite, plano gratuito):** nas mesmas 63 perguntas, 95% das respostas objetivas corretas (20 de 21), citação válida em 98% das respostas (contra 16% do modelo local), 100% de recusa correta fora do escopo, 7,1 s por resposta. É um modelo pequeno e rápido, não o Claude; n pequeno (IC 95% 86–100% nas objetivas).
- **O que mudou na avaliação:** o 0,86 de Hit@1 que este README mostrava vinha de 13 documentos escritos pelo autor e estava inflado. Em documentos reais o melhor é 0,68. Os dois resultados ficam registrados abaixo.
- **Limites:** perguntas escritas pelo autor, não por terceiros; intervalos de confiança largos (n = 47); nenhum modelo de fronteira (nem o Claude) foi medido; sem tráfego real.
- **Rodar sem chave de API:** `pip install -e ".[app,dev]" && python -m rag_cambio.cli "Como é calculada a PTAX?"`
- **Reproduzir o corpus real:** `python scripts/build_corpus.py && python eval/real/run_real.py` (detalhes em [`documentacao/RESULTADOS_CORPUS_REAL.md`](documentacao/RESULTADOS_CORPUS_REAL.md)).

Assistente de perguntas e respostas sobre o **mercado de câmbio brasileiro** que responde **somente com base em documentos**, cita a fonte de cada afirmação e **recusa** quando a resposta não está na base.

O foco do projeto é a **engenharia de avaliação** de um sistema RAG: busca híbrida (BM25 + LSA com fusão por RRF), divisão dev/teste, intervalos de confiança por bootstrap, ablação de componentes, análise de erros, métricas de ancoragem e testes de segurança contra injeção indireta de prompt.

## Arquitetura

```mermaid
flowchart LR
    Q[Pergunta] --> R1[BM25]
    Q --> R2[LSA - espaço semântico latente]
    R1 --> F[Fusão RRF]
    R2 --> F
    F --> M[MMR opcional]
    M --> G{Filtro de relevância<br/>cosseno + cobertura IDF}
    G -- sem trecho relevante --> N[Recusa: não encontrei nos documentos]
    G -- trechos --> L[Geração: Claude com contexto delimitado<br/>ou modo offline extrativo]
    L --> A[Resposta com citações n e fontes]
```

| Etapa | Implementação | Arquivo |
|---|---|---|
| Ingestão | divisão por seção com limite de tamanho e metadados | `ingest.py` |
| Busca lexical | **BM25** (Okapi) implementado sobre matriz esparsa | `retriever.py` |
| Busca semântica | **LSA**: TF-IDF com bigramas + SVD truncado, similaridade do cosseno | `retriever.py` |
| Fusão | **Reciprocal Rank Fusion** (Cormack et al., 2009) | `retriever.py` |
| Diversidade | **MMR** (Carbonell & Goldstein, 1998), opcional | `retriever.py` |
| Recusa | cosseno mínimo + **cobertura ponderada por IDF** dos termos da pergunta | `retriever.py` |
| Geração | Claude (API) ou extrativo offline; contexto sanitizado contra injeção | `llm.py` |
| Métricas | Hit@k, MRR, nDCG, bootstrap, groundedness, validade de citações, juiz LLM | `metrics.py`, `llm.py` |

Documentação detalhada: [`documentacao/ARQUITETURA.md`](documentacao/ARQUITETURA.md), [`documentacao/DECISOES.md`](documentacao/DECISOES.md) e [`documentacao/RESULTADOS.md`](documentacao/RESULTADOS.md).

## Como avaliamos

- **Base:** 13 documentos didáticos sobre câmbio (49 trechos).
- **Perguntas:** 97 no escopo (cada uma com o trecho-alvo anotado: arquivo + seção) e 22 fora do escopo, das quais 11 "difíceis" por serem vizinhas do domínio (ex.: "Qual a cotação do dólar hoje?").
- **Separação dev/teste:** os hiperparâmetros (BM25 k1 e b, dimensões do LSA, k do RRF, limiares do filtro) foram ajustados **apenas** no dev (`eval/tune.py`, 32 + 7 perguntas). O teste (65 + 15) só foi usado para os números finais; as 48 perguntas novas do teste foram escritas depois do ajuste, parafraseadas, sem copiar o vocabulário dos documentos.
- **Estatística:** média com IC de 95% por bootstrap (2000 reamostragens) e diferenças **pareadas** entre métodos.

## Resultados (conjunto de teste, n = 65 perguntas no escopo + 15 fora do escopo)

| Método | Hit@1 | Hit@3 | MRR | nDCG@10 |
|---|---|---|---|---|
| TF-IDF (baseline original) | 0,738 | 0,908 | 0,827 [0,75–0,89] | 0,862 |
| BM25 (ajustado) | 0,800 | 0,892 | 0,857 [0,78–0,92] | 0,884 |
| LSA (ajustado) | 0,662 | 0,862 | 0,770 [0,69–0,85] | 0,819 |
| Híbrido BM25 + LSA (RRF) | 0,785 | 0,892 | 0,849 [0,77–0,92] | 0,875 |
| **Híbrido + cross-encoder (perfil semântico)** | **0,862** | 0,908 | **0,894** [0,82–0,95] | 0,909 |

Filtro de relevância (quem decide se há contexto para responder), limiar escolhido só no dev:

| Filtro | Aceita no escopo (n=65) | Recusa fora do escopo (n=15) |
|---|---|---|
| Cobertura lexical (padrão offline) | 57% [45–68] | 93% [70–99] |
| **Cross-encoder (perfil semântico)** | **95% [87–98]** | 87% [62–96] |

**O que os números dizem, sem exagero:**

1. **Diagnóstico do gargalo.** Com o teste ampliado, o filtro lexical rejeitava 43% das perguntas legítimas: ele exige palavras em comum e não entende paráfrase (no dev, onde foi ajustado, aceitava 88%). Trocar o juiz de relevância por um cross-encoder multilíngue (`BAAI/bge-reranker-v2-m3` int8) sobe a aceitação para 95%; a recusa fora do escopo cai de 93% para 87%, mas o intervalo é largo (n = 15) e a diferença não é significativa.
2. O cross-encoder também melhora o ranking no teste: Hit@1 0,785 → 0,862 e MRR +0,044 (IC pareado −0,015 a +0,105, inclui zero). No dev, saturado (MRR 0,984), fica ligeiramente pior. Custo: ~2 s por pergunta em CPU contra ~0,01 s, e um modelo de 0,57 GB.
3. O híbrido BM25+LSA **não é melhor que o BM25 sozinho** (−0,008 de MRR, IC inclui zero). Mantenho-o por ser competitivo e ter ganho sobre o LSA isolado (+0,079, significativo), mas a base é pequena e homogênea.
4. Falsos aceites persistem em perguntas vizinhas ("Qual a cotação do dólar hoje?", PTAX de ontem). Erros de ranking restantes: seções vizinhas (ex.: "Instituições autorizadas" vs "Lei do novo marco"). Detalhes em `documentacao/RESULTADOS.md` e `RESULTADOS_GATE.md`.

Perfil recomendado: `rag_cambio.rerank.semantic_pipeline()` (ou `RAG_SEMANTIC=1` na API; exige `pip install ".[dense]"`). O padrão continua offline e sem modelos.

Reproduzir: `python eval/tune.py` → `python eval/run_ablation.py` → `python eval/run_eval.py`.

## Segurança e robustez

- **Injeção indireta de prompt:** os trechos entram no prompt dentro de um bloco `<contexto>` tratado como dado, e as tags de delimitação são removidas do texto dos documentos para que um documento não consiga "fechar" o bloco (`sanitize`, com teste).
- **Citações verificáveis:** `citation_validity` e `groundedness` medem se as citações apontam para trechos existentes e se a resposta usa termos do contexto.
- **Juiz LLM opcional** (`judge_faithfulness`): avalia a fidelidade da resposta ao contexto, testado com cliente simulado.

## Como rodar

```bash
git clone https://github.com/stroiekt-design/rag-cambio.git && cd rag-cambio
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"

python -m rag_cambio.cli "Como é calculada a PTAX?"           # método híbrido (padrão)
python -m rag_cambio.cli "O que é um NDF?" --metodo bm25 --mmr 0.5
streamlit run app.py                                           # interface web
pytest                                                         # 50 testes
ruff check . && mypy src                                       # estilo e tipos
uvicorn rag_cambio.api:app                                     # API: GET /health, POST /ask (pip install -e ".[api]")
```

Com `ANTHROPIC_API_KEY`, o Claude escreve as respostas (`RAG_MODEL` troca o modelo); sem ela, com `GEMINI_API_KEY` (chave gratuita do Google AI Studio) o Gemini escreve as respostas (`RAG_GEMINI_MODEL` troca o modelo; avaliação: `python eval/real/run_generation.py --generate --gemini`); sem nenhuma das duas, o modo offline devolve as frases mais relevantes dos trechos.

## Use com os documentos da sua empresa

```bash
pip install -e ".[ingest]"                                     # leitura de PDF e HTML
python -m rag_cambio.cli "Qual o limite de exposição por cliente?" --docs ./politicas -r
RAG_DOCS=./politicas RAG_RECURSIVE=1 uvicorn rag_cambio.api:app   # API sobre o seu corpus
```

Lê `.md`, `.txt`, `.html` (descarta menus, scripts e rodapés) e `.pdf` com texto selecionável (uma seção por página, citada como `arquivo.pdf — Página N`). Subpastas com `-r`; a fonte citada é o caminho relativo, então arquivos homônimos não se confundem. Um arquivo corrompido é pulado com aviso, sem derrubar o índice. PDF escaneado (imagem) precisa de OCR antes e **não** é tratado aqui. Sem chave de API, a resposta é extrativa: só frases dos trechos recuperados, com citação, e a recusa (`NAO_ENCONTRADO`) continua valendo, então não há alucinação por construção, ao custo de respostas menos fluentes. A avaliação deste README (n = 65) é sobre o corpus de câmbio do repositório: **em outro corpus, meça de novo** com perguntas suas (`eval/questions.json` mostra o formato).

## Operação em produção

Variáveis: `RAG_API_KEYS` (chaves aceitas em `X-API-Key`; vazio = sem autenticação), `RAG_RATE_LIMIT` (req/min por cliente), `RAG_DOCS`, `RAG_RECURSIVE`, `RAG_SEMANTIC=1` (filtro semântico com cross-encoder), `ANTHROPIC_API_KEY` (opcional). `X-Request-ID` em toda resposta e nos logs JSON, `/metrics` no formato Prometheus, `HEALTHCHECK` no Dockerfile e `docker-compose.yml` endurecido (somente leitura, sem capacidades, limites de memória). Ver `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`.

## Docker (verificado)

```bash
docker build -t rag-cambio . && docker run --rm -p 8000:8000 rag-cambio
```

Build e execução foram testados de verdade (não só escritos): `GET /health` e `POST /ask` responderam com a imagem de 633 MB, rodando como usuário não-root. Observação: em ambientes atrás de proxy HTTPS corporativo o `pip` dentro do build pode rejeitar o certificado; nesse caso passe o CA da empresa via `PIP_CERT`. O Dockerfile do repositório não muda.

## Limitações

- Base pequena e escrita pelo autor: os resultados indicam o comportamento do pipeline, **não** o desempenho em um corpus real.
- O LSA com 49 trechos é um espaço semântico modesto. A busca densa multilíngue (`eval/run_dense.py`, `documentacao/RESULTADOS_DENSO.md`) sozinha é pior que o híbrido (MRR 0,728 contra 0,849 no teste de 65) e somada a ele não muda nada (+0,003, IC inclui zero). O cross-encoder (`eval/run_rerank.py`, `run_gate.py`) é a melhoria que se sustenta.
- Perguntas em inglês ou espanhol são recusadas com uma mensagem de idioma (heurística de palavras funcionais, `lang.py`), pois a base e o portão de relevância são em português.
- Logs estruturados em JSON (stderr) por consulta: latência, recusa, nº de citações, método.
- A qualidade das respostas escritas pelo Claude não foi medida (sem chave da Anthropic no desenvolvimento). `eval/run_eval.py` mede isso quando a chave está disponível. A geração foi medida com o Gemini 3.1 Flash Lite e com um Qwen local de 1,5 B, sobre perguntas escritas por mim e n pequeno; o único erro do Gemini com resposta esperada (r08) ocorreu porque o trecho recuperado não nomeava a autoridade.
- Os documentos são **resumos didáticos** e não substituem a regulamentação oficial do Banco Central.

## Estrutura

```
docs/             base de conhecimento (13 documentos)
src/rag_cambio/   ingest, retriever, llm, pipeline, metrics, cli
eval/             perguntas anotadas, tune, ablação, avaliação ponta a ponta
documentacao/     arquitetura, decisões de projeto, resultados
tests/            50 testes automatizados
```

## Referências

Robertson & Zaragoza (2009) *The Probabilistic Relevance Framework: BM25 and Beyond* · Deerwester et al. (1990) *Indexing by Latent Semantic Analysis* · Cormack, Clarke & Buettcher (2009) *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (SIGIR) · Carbonell & Goldstein (1998) *The Use of MMR, Diversity-Based Reranking* · Lewis et al. (2020) *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* · Greshake et al. (2023) *Not what you've signed up for: indirect prompt injection*.

## Licença

MIT
