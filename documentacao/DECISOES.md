# Decisões de projeto

**D1. Busca local em vez de API de embeddings.** Mantém o índice determinístico, gratuito e testável offline, e permite medir cada componente. Custo: o LSA captura semântica de forma limitada. Revisitar com embeddings neurais quando houver corpus maior.

**D2. BM25 implementado do zero.** Evita dependência extra e documenta o algoritmo. Validado por testes (termo raro, termo desconhecido).

**D3. Fusão por RRF.** Dispensa calibrar escalas. Alternativas (combinação linear com normalização) ficam como extensão.

**D4. Dev/teste separados.** Todo ajuste usa o dev; o teste é lido uma vez para relatar. Com poucas perguntas, os intervalos são largos e isso é dito no README.

**D5. Filtro de recusa lexical.** Simples e explicável, mas com falsos aceites em perguntas vizinhas do domínio e falsas recusas em paráfrases. No modo Claude, o marcador `NAO_ENCONTRADO` é a segunda linha de defesa.

**D6. Sanitização do contexto.** Trechos são dados, não instruções. Remover as tags do delimitador impede que um documento escape do bloco (OWASP LLM01).

**D7. Métricas de resposta sem juiz por padrão.** Validade de citações e ancoragem lexical são baratas e determinísticas; o juiz LLM é opcional por custo e por ter viés próprio.

**D8. Limite duro de chunk (correção de bug).** A divisão por frases não respeitava `max_chars` quando o texto não tinha pontuação (um chunk de 15.999 caracteres para limite de 300). Agora há quebra por palavras e, em último caso, por caracteres; teste de regressão cobre sem perda de conteúdo.

**D9. Busca densa opcional, não padrão.** O encoder multilíngue (fastembed, MiniLM-L12) entra via injeção (`dense_encoder`), sem dependência obrigatória. Medido: pior sozinho e sem ganho comprovado em RRF (n pequeno). Mantido fora do padrão por custo de dependência e falta de evidência.

**D10. Recusa explícita por idioma.** "What is PTAX?" era recusada como "sem resposta", o que mascarava o motivo. Agora a mensagem diz que a base é em português. Heurística simples; falso positivo medido em 0 das 61 perguntas do conjunto de avaliação.

**Sobre o "teto de k = 20" observado numa sondagem:** não é bug. A base tem 49 trechos e o portão de relevância (cosseno e cobertura) rejeita os demais; `search(k=500)` devolve só o que passa no filtro.

## D11. Juiz de relevância semântico (cross-encoder) como perfil recomendado
**Problema:** com o teste ampliado (65 perguntas parafraseadas), o filtro por cobertura lexical aceitava só 57% das perguntas legítimas. **Decisão:** perfil opcional em que o cross-encoder (bge-reranker-v2-m3 int8) reranqueia o top-10 e decide a relevância por limiar (τ = −2,0, escolhido apenas no dev). **Custo:** ~2 s por pergunta em CPU e 0,57 GB. **Limite:** a recusa fora do escopo ficou em 87% (n = 15, IC largo). O padrão continua offline e sem modelos.
