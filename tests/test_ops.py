"""Camada operacional: autenticação por chave, limite de taxa, id de requisição e métricas."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from rag_cambio.api import app  # noqa: E402
from rag_cambio.ops import RateLimiter  # noqa: E402

client = TestClient(app)


def test_health_e_metrics_nunca_exigem_chave(monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", "segredo")
    assert client.get("/health").status_code in (200, 500)  # 500 só se o dataset/docs faltarem; nunca 401
    assert client.get("/metrics").status_code == 200


def test_rota_protegida_exige_chave(monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", "segredo,outra")
    assert client.post("/ask", json={}).status_code == 401
    assert client.post("/ask", json={}, headers={"X-API-Key": "errada"}).status_code == 401
    # com chave válida passa da autenticação (422 = corpo inválido, não 401)
    assert client.post("/ask", json={}, headers={"X-API-Key": "outra"}).status_code != 401


def test_sem_chaves_configuradas_nao_autentica(monkeypatch):
    monkeypatch.delenv("RAG_API_KEYS", raising=False)
    assert client.post("/ask", json={}).status_code != 401


def test_request_id_e_reaproveitado_ou_gerado():
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["x-request-id"] == "abc123"
    assert len(client.get("/health").headers["x-request-id"]) == 16


def test_limite_de_taxa_responde_429(monkeypatch):
    monkeypatch.delenv("RAG_API_KEYS", raising=False)
    monkeypatch.setenv("RAG_RATE_LIMIT", "2")
    codes = [client.post("/ask", json={}, headers={"X-Forwarded": "rl"}).status_code for _ in range(4)]
    assert codes[-1] == 429 and codes[0] != 429


def test_janela_deslizante():
    rl = RateLimiter()
    assert rl.allow("a", 1, now=0.0) and not rl.allow("a", 1, now=30.0) and rl.allow("a", 1, now=61.0)


def test_metricas_contam_requisicoes():
    client.get("/health")
    body = client.get("/metrics").text
    assert "http_requests_total" in body and 'path="/health"' in body
