import pytest

from rag_cambio.llm import GeminiGenerator, get_generator


def test_gemini_exige_chave(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GeminiGenerator()


def test_get_generator_usa_gemini_quando_so_ha_chave_do_google(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    assert get_generator().mode == "gemini"
