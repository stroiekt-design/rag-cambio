# Registro de decisões (ADR)

## ADR-1: avaliar em documentos reais, além dos escritos pelo autor
**Contexto:** o corpus inicial tinha 13 documentos escritos pelo próprio autor; qualquer método lexical parece bom quando pergunta e texto compartilham vocabulário.
**Decisão:** montar um corpus de fontes públicas (`scripts/build_corpus.py`) e medir de novo, com splits dev, test e test2 (test2 escrito depois de congelar a configuração).
**Consequência:** o Hit@1 caiu de 0,86 para 0,68. O número menor é o honesto e é o que o README apresenta.

## ADR-2: não versionar o texto do corpus, só o script e o manifesto
**Decisão:** o repositório guarda o script que baixa e converte as fontes e o manifesto com sha256; o markdown gerado e os PDFs ficam fora do Git.
**Por quê:** evita redistribuir material de terceiros e mantém o repositório leve. **Custo:** reproduzir exige acesso à rede e as fontes podem mudar (o sha256 do manifesto denuncia a mudança).

## ADR-3: escolher a configuração só no dev
**Decisão:** modelo de embedding, uso do título, limiar do filtro e cross-encoder foram escolhidos no dev; test e test2 só medem. Intervalos por bootstrap e diferenças pareadas.
**Consequência:** com n = 47 os intervalos são largos; diferenças pequenas entre métodos não são conclusivas e o README diz isso.

## ADR-4: embedding assimétrico (e5) com título do documento no índice
**Por quê:** o MiniLM de paráfrase, treinado para similaridade e não para busca, ficou abaixo do BM25 neste corpus. O e5 distingue pergunta de passagem, e o título desambigua trechos de normas parecidas (dev: MRR 0,63 para 0,70).
**Custo:** modelo de ~2 GB e consulta de ~100 ms em CPU.

## ADR-5: cross-encoder como reranker e como portão de recusa
**Decisão:** reordenar os 10 primeiros com o cross-encoder e recusar quando a melhor pontuação fica abaixo de um limiar (-2,1) escolhido no dev.
**Resultado:** MRR 0,795 e recusa de 75–88% das perguntas fora do escopo, aceitando 96–100% das legítimas. **Custo:** 1,3 a 1,7 s por pergunta em 2 CPUs.
**Alternativa:** perfil rápido BM25 + e5 (cerca de 1 ms com vetores em cache, MRR 0,73), estatisticamente próximo do cross-encoder no teste.

## ADR-6: geração por interface plugável, com modo local
**Decisão:** `llm.py` aceita Claude (API), um modelo local via transformers ou um modo extrativo. **Por quê:** sem chave dá para medir fim a fim, e a camada de recuperação não depende do gerador. **Limite:** os números de geração valem só para o modelo local usado.
