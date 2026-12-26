# Arquitetura

## Visão geral

O pipeline tem quatro estágios independentes e testáveis: **ingestão → recuperação → filtro de relevância → geração**. Cada estágio tem interface simples (`build_chunks`, `Retriever.search`, `Generator.generate`, `RagPipeline.ask`), o que permite avaliar cada um isoladamente.

## Recuperação

| Método | Score | Quando ajuda |
|---|---|---|
| TF-IDF | cosseno em unigramas+bigramas, `sublinear_tf` | baseline; bom com termos exatos |
| BM25 | `idf · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))` | termos raros e trechos de tamanhos diferentes |
| LSA | cosseno no espaço SVD truncado do TF-IDF | sinônimos e paráfrases que dividem contexto |
| Híbrido | RRF sobre as listas de BM25 e LSA: `Σ 1/(k + posição)` | combina evidência lexical e semântica sem calibrar escalas de score |

O RRF é usado porque funde **posições**, não scores, então dispensa normalizar escalas diferentes (cosseno vs. BM25).

## Filtro de relevância (recusa)

Um trecho só segue para a geração se (a) o cosseno TF-IDF com a pergunta é ≥ `min_score` e (b) a **cobertura** é ≥ `min_coverage`. A cobertura é a fração do peso IDF dos termos da pergunta presente no trecho; termos que não existem em nenhum documento recebem o IDF máximo, o que derruba a cobertura de perguntas fora do domínio ("bolo", "cenoura") mesmo quando uma palavra comum coincide.

## Geração

- **Claude:** prompt de sistema com regras (só o contexto, citar `[n]`, responder `NAO_ENCONTRADO` se não houver base); trechos dentro de `<contexto>` sanitizado.
- **Offline:** escolhe a frase de cada trecho com maior sobreposição de termos com a pergunta.

## Complexidade

Com `n` trechos e `V` termos: índice BM25 e TF-IDF O(nnz); SVD O(n·V·d). Consulta: O(termos da pergunta × documentos com o termo) para BM25, O(n·d) para LSA. Em 49 trechos, uma consulta híbrida leva menos de 1 ms.
