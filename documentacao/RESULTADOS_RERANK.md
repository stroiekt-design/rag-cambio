# Ablação com reranqueador cross-encoder

Modelo: BAAI/bge-reranker-v2-m3-int8 (fastembed/ONNX). IC 95% bootstrap.

## dev (n=32)

| Método | Hit@1 | Hit@3 | MRR | nDCG@10 | s/pergunta |
|---|---|---|---|---|---|
| Híbrido BM25+LSA (atual) | 0.969 [0.91–1.00] | 1.000 [1.00–1.00] | 0.984 [0.95–1.00] | 0.988 [0.97–1.00] | 0.01 |
| + reranker bge-reranker-v2-m3-int8 (top 10) | 0.938 [0.84–1.00] | 0.969 [0.91–1.00] | 0.961 [0.90–1.00] | 0.971 [0.92–1.00] | 2.15 |

MRR reranker − atual: (-0.0234375, -0.0859375, 0.03125)

## test (n=65)

| Método | Hit@1 | Hit@3 | MRR | nDCG@10 | s/pergunta |
|---|---|---|---|---|---|
| Híbrido BM25+LSA (atual) | 0.785 [0.68–0.88] | 0.892 [0.82–0.95] | 0.849 [0.77–0.92] | 0.875 [0.81–0.93] | 0.00 |
| + reranker bge-reranker-v2-m3-int8 (top 10) | 0.862 [0.77–0.94] | 0.908 [0.83–0.97] | 0.894 [0.82–0.95] | 0.909 [0.84–0.96] | 2.49 |

MRR reranker − atual: (0.04435897435897436, -0.015384615384615385, 0.10539102564102557)

