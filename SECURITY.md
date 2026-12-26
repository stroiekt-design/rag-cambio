# Política de segurança

## Reportar uma vulnerabilidade
Abra um *security advisory* privado no GitHub (aba **Security → Report a vulnerability**) em vez de uma issue pública.
Respondemos em até 5 dias úteis. Não publique detalhes antes de haver correção.

## Modelo de ameaça (resumo)
- **Autenticação:** cabeçalho `X-API-Key`, chaves em `RAG_API_KEYS` (comparação em tempo constante). `/health` e `/metrics` são abertos
  de propósito (sondas e Prometheus) e não devolvem dados de negócio; restrinja-os por rede/ingress se necessário.
- **Limite de taxa:** `RAG_RATE_LIMIT` (req/min por cliente), em memória e por processo. Com várias réplicas, aplique também no gateway.
- **Segredos:** nunca versionados (`.env` no `.gitignore`); a imagem não embute chaves. Rotacione chaves via variável de ambiente.
- **Container:** usuário não-root, `read_only`, `cap_drop: ALL`, `no-new-privileges`, limites de memória e processos (ver `docker-compose.yml`).
- **Logs:** JSON com `request_id`; não registram o corpo das perguntas além do necessário para depuração local.
- **Dependências:** `pip-audit` roda no CI; o Dependabot abre PRs semanais.

## Limitações conhecidas
Ver a seção "Limitações" do README. O projeto é um estudo/portfólio com avaliação reproduzível, não uma certificação de segurança.
