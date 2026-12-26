# Contribuindo

1. `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,api]"`
2. Antes de abrir PR: `ruff check . && mypy src && pytest -q` (o CI roda o mesmo, mais a avaliação e o build Docker).
3. Mudou comportamento? Atualize testes **e** o `CHANGELOG.md`. Mudou uma métrica? Rode a avaliação e atualize o README com o número novo,
   inclusive quando piorar: resultados não são reescritos para parecer melhores.
4. Commits pequenos, mensagem no imperativo. Sem segredos, dados reais ou dados de empregadores nos exemplos.
