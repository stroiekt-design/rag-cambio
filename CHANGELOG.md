# Changelog
Formato: [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/).

## [0.3.0]
### Adicionado
- Camada operacional da API (`ops.py`): autenticação por `X-API-Key`, `X-Request-ID` nos logs e respostas, limite de taxa, `/metrics` (Prometheus).
- `HEALTHCHECK` no Dockerfile, `docker-compose.yml` endurecido, `SECURITY.md`, `CONTRIBUTING.md`, Dependabot e `pip-audit` no CI.

## [0.2.0]
- Avaliação rigorosa com intervalos de confiança, FastAPI, Dockerfile, logging JSON, ruff/mypy no CI.
