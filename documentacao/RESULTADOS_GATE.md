# Filtro de relevância: cobertura lexical vs. cross-encoder

Modelo: BAAI/bge-reranker-v2-m3-int8. Limiar τ = -1.99, escolhido **só no dev** (ponto médio entre o maior score fora do escopo e o menor no escopo).

| Conjunto | Filtro | Aceita no escopo | Recusa fora do escopo | Recusa difíceis |
|---|---|---|---|---|
| dev (n=32/7) | lexical (atual) | 88% [72%–95%] | 100% [65%–100%] | 100% (3) |
| dev (n=32/7) | cross-encoder | 100% [89%–100%] | 100% [65%–100%] | 100% (3) |
| test (n=65/15) | lexical (atual) | 57% [45%–68%] | 93% [70%–99%] | 88% (8) |
| test (n=65/15) | cross-encoder | 95% [87%–98%] | 87% [62%–96%] | 75% (8) |

Hit@1 no teste (n=65): híbrido 0.785 [0.68–0.88] → com cross-encoder 0.862 [0.77–0.94].
