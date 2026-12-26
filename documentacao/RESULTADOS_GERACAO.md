# Resultados de geração

## LLM local (Qwen2.5-1.5B-Instruct, CPU, sem chave)

Perguntas dos splits test e test2 (47 no escopo, 16 fora do escopo), com os 4 trechos que o pipeline congelado recupera. A "resposta correta" exige que a resposta contenha a chave esperada (valor ou termo escrito a partir da evidência) e só foi avaliada nas 21 perguntas que têm chave curta e objetiva.

| Métrica | Resultado |
|---|---|
| Resposta correta (n=21) | 0,857 (18/21) [IC 0,67–1,00] |
| Contexto recuperado continha a evidência | 1,00 das 47 (com k=4) |
| Citação em formato válido | 0,16 |
| Ancoragem lexical na resposta | 0,76 |
| Recusa correta fora do escopo (n=16) | 0,94 |
| Tempo por resposta (2 CPUs) | 10 s |

Leitura honesta: o recuperador entrega o trecho certo e o modelo de 1,5 B acerta a maioria das respostas objetivas, mas quase nunca cita no formato `[n]` pedido (16%), então a camada de citação precisa de um modelo maior ou de pós-processamento. Estes números valem para este modelo pequeno; não foram medidos com um modelo de fronteira (não há chave de API). A chave de resposta correta é uma checagem por texto, não um juiz humano.
