"""Pipeline completo: pergunta -> recuperação -> geração -> resposta com fontes."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .ingest import build_chunks
from .lang import foreign_language
from .llm import NOT_FOUND_MARKER, Generator, get_generator
from .log import get_logger
from .retriever import METHODS, Hit, Retriever

NOT_FOUND_TEXT = "Não encontrei essa informação nos documentos fornecidos."
LANG_TEXT = "Esta base está em português; reformule a pergunta em português (detectei {lang})."
log = get_logger()


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    section: str
    score: float
    text: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    mode: str = "offline"


class RagPipeline:
    def __init__(
        self,
        docs_dir: str | Path = "docs",
        generator: Generator | None = None,
        k: int = 4,
        min_score: float = 0.05,
        min_coverage: float = 0.6,
        method: str = "hybrid",
        mmr_lambda: float | None = None,
        reranker=None,
        rerank_min: float | None = None,
        recursive: bool = False,
        retriever: Retriever | None = None,
    ):
        """`retriever` permite injetar um índice já montado (ex.: denso com e5); ele define o método de busca."""
        if retriever is not None:
            method = retriever.method
        elif method not in METHODS:
            raise ValueError(f"método inválido: {method!r}. Use um de {METHODS}.")
        self.retriever = retriever or Retriever(build_chunks(docs_dir, recursive=recursive), method=method, reranker=reranker, rerank_min=rerank_min)
        self.method = method
        self.mmr_lambda = mmr_lambda
        self.generator = generator or get_generator()
        self.k = k
        self.min_score = min_score
        self.min_coverage = min_coverage

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.search(
            question,
            k=self.k,
            min_score=self.min_score,
            min_coverage=self.min_coverage,
            method=self.method,
            mmr_lambda=self.mmr_lambda,
        )

    def ask(self, question: str) -> Answer:
        started = time.perf_counter()
        answer = self._ask(question)
        log.info(
            "ask",
            extra={"question_chars": len(question), "refused": answer.refused, "citations": len(answer.citations),
                   "mode": answer.mode, "method": self.method, "latency_ms": round((time.perf_counter() - started) * 1000, 1)},
        )
        return answer

    def _ask(self, question: str) -> Answer:
        mode = self.generator.mode
        lang = foreign_language(question)
        if lang:
            return Answer(question, LANG_TEXT.format(lang=lang), [], refused=True, mode=mode)
        hits = self.retrieve(question)
        if not hits:
            return Answer(question, NOT_FOUND_TEXT, [], refused=True, mode=mode)

        text = self.generator.generate(question, hits)
        if not text or NOT_FOUND_MARKER in text:
            return Answer(question, NOT_FOUND_TEXT, [], refused=True, mode=mode)

        citations = [
            Citation(n, h.chunk.source, h.chunk.section, round(h.score, 3), h.chunk.text)
            for n, h in enumerate(hits, start=1)
        ]
        # Se o texto cita números específicos, mostra só as fontes realmente citadas.
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        used = [c for c in citations if c.number in cited]
        return Answer(question, text, used or citations, refused=False, mode=mode)
