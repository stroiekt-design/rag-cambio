"""Camada operacional da API: autenticação por chave, id de requisição, limite de taxa e métricas.

Tudo é opcional e configurado por variáveis de ambiente (12-factor), sem dependências extras:

- ``RAG_API_KEYS``: chaves aceitas, separadas por vírgula, no cabeçalho ``X-API-Key``. Vazio = sem autenticação
  (só para desenvolvimento local; o ``/health`` e o ``/metrics`` nunca exigem chave).
- ``RAG_RATE_LIMIT``: requisições por minuto por cliente (chave ou IP). 0/ausente = sem limite.
- Cada resposta carrega ``X-Request-ID`` (reaproveita o do cliente, se vier) e o mesmo id entra nos logs.
- ``GET /metrics``: contadores no formato texto do Prometheus.

O limite de taxa é em memória e por processo: suficiente para um serviço de uma réplica ou como defesa em
profundidade atrás de um gateway; com várias réplicas, use o limite do gateway/ingress.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

PREFIX = "RAG"
log = logging.getLogger("rag_cambio.api")
OPEN_PATHS = {"/health", "/metrics", "/docs", "/openapi.json", "/redoc"}


def _keys() -> list[str]:
    return [k.strip() for k in os.getenv(f"{PREFIX}_API_KEYS", "").split(",") if k.strip()]


class Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.seconds: dict[str, float] = defaultdict(float)

    def observe(self, method: str, path: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[(method, path, status)] += 1
            self.seconds[path] += seconds

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE http_requests_total counter"]
            for (m, p, s), n in sorted(self.requests.items()):
                lines.append(f'http_requests_total{{method="{m}",path="{p}",status="{s}"}} {n}')
            lines.append("# TYPE http_request_seconds_sum counter")
            for p, t in sorted(self.seconds.items()):
                lines.append(f'http_request_seconds_sum{{path="{p}"}} {t:.6f}')
        return "\n".join(lines) + "\n"


class RateLimiter:
    """Janela deslizante de 60 s por cliente."""

    def __init__(self) -> None:
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, who: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.hits[who]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


def install(app: FastAPI) -> Metrics:
    metrics, limiter = Metrics(), RateLimiter()

    @app.middleware("http")
    async def ops(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        path, started = request.url.path, time.perf_counter()
        status, response = 500, None
        try:
            keys = _keys()
            supplied = request.headers.get("x-api-key", "")
            who = supplied or (request.client.host if request.client else "anon")
            if path not in OPEN_PATHS and keys and not any(hmac.compare_digest(supplied, k) for k in keys):
                response = JSONResponse({"detail": "chave de API ausente ou inválida"}, status_code=401)
            else:
                limit = int(os.getenv(f"{PREFIX}_RATE_LIMIT", "0") or 0)
                if path not in OPEN_PATHS and limit > 0 and not limiter.allow(who, limit):
                    response = JSONResponse({"detail": "limite de requisições excedido"}, status_code=429, headers={"Retry-After": "60"})
                else:
                    response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            seconds = time.perf_counter() - started
            metrics.observe(request.method, path, status, seconds)
            log.info("request", extra={"request_id": rid, "method": request.method, "path": path, "status": status, "seconds": round(seconds, 4)})

    @app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
    def metrics_endpoint() -> str:
        return metrics.render()

    return metrics
