"""Recuperação de trechos: TF-IDF, BM25, LSA (semântico denso) e fusão híbrida por RRF.

Tudo roda localmente, sem API de embeddings, o que torna a busca determinística e
permite medir cada componente com rigor (ver `eval/run_ablation.py`).

Referências:
  - BM25: Robertson & Zaragoza (2009), "The Probabilistic Relevance Framework: BM25 and Beyond".
  - LSA: Deerwester et al. (1990), "Indexing by Latent Semantic Analysis".
  - RRF: Cormack, Clarke & Buettcher (2009), "Reciprocal Rank Fusion outperforms Condorcet...".
  - MMR: Carbonell & Goldstein (1998), "The Use of MMR, Diversity-Based Reranking...".
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize as l2_normalize

from .ingest import Chunk

_STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "e", "ou", "que",
    "se", "ao", "aos", "como", "qual", "quais", "quando", "onde", "quem", "sao",
    "ser", "foi", "tem", "ha", "mais", "menos", "muito", "seu", "sua", "seus", "suas",
    "este", "esta", "esse", "essa", "isso", "isto", "pelo", "pela", "entre", "sobre",
    "ate", "ja", "nao", "sim", "pode", "podem", "deve", "devem", "fazer", "feita",
    "feito", "quanto", "quantos", "quantas", "cada", "todo", "toda", "todos", "todas",
    "serve", "significa", "funciona", "existe", "ganhou", "define",
}

_TOKEN = re.compile(r"[a-z0-9]+")
METHODS = ("tfidf", "bm25", "lsa", "hybrid")  # sempre disponíveis
ALL_METHODS = (*METHODS, "dense")  # "dense" exige `dense_encoder`


def normalize(text: str) -> str:
    """Minúsculas e sem acentos."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def analyze(text: str) -> list[str]:
    """Tokeniza, remove stopwords e aplica um stemmer simples por prefixo (5 letras)."""
    tokens = [t for t in _TOKEN.findall(normalize(text)) if t not in _STOPWORDS]
    return [t[:5] if len(t) > 5 else t for t in tokens]


def _with_bigrams(text: str) -> list[str]:
    tokens = analyze(text)
    return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Funde listas ranqueadas: score(d) = soma de 1 / (k + posição de d em cada lista)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + position)
    return fused


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosseno TF-IDF (usado no filtro de relevância)
    coverage: float = 1.0  # fração (ponderada por IDF) dos termos da pergunta presentes no trecho
    rank_score: float = 0.0  # score do método de ranqueamento escolhido


class Retriever:
    """Índice sobre os chunks com quatro métodos de ranqueamento.

    Parâmetros principais (valores padrão escolhidos no conjunto *dev*; ver `eval/tune.py`):
      bm25_k1, bm25_b: saturação de frequência e normalização de tamanho do BM25;
      lsa_dims: dimensões do espaço semântico latente;
      rrf_k: constante da fusão por rank recíproco;
      hybrid_members: métodos fundidos no modo "hybrid".
    """

    def __init__(
        self,
        chunks: list[Chunk],
        method: str = "hybrid",
        bm25_k1: float = 2.0,
        bm25_b: float = 0.6,
        lsa_dims: int = 16,
        rrf_k: int = 60,
        hybrid_members: tuple[str, ...] = ("bm25", "lsa"),
        dense_encoder: Callable[[list[str]], np.ndarray] | None = None,
        reranker: Callable[[str, list[str]], list[float]] | None = None,
        rerank_top: int = 10,
        rerank_min: float | None = None,
        context_title: bool = False,
        dense_query_encoder: Callable[[list[str]], np.ndarray] | None = None,
    ):
        if not chunks:
            raise ValueError("É preciso ao menos um chunk para criar o índice.")
        if method not in ALL_METHODS:
            raise ValueError(f"método inválido: {method!r}. Use um de {ALL_METHODS}.")
        self.chunks = chunks
        self.method = method
        self.bm25_k1, self.bm25_b = bm25_k1, bm25_b
        self.rrf_k = rrf_k
        self.hybrid_members = hybrid_members
        self._encoder = dense_encoder
        self._query_encoder = dense_query_encoder or dense_encoder  # modelos assimétricos (e5) usam prefixos distintos
        self.reranker = reranker  # cross-encoder opcional: reordena os `rerank_top` melhores candidatos
        self.rerank_top = rerank_top
        self._reranked: set[int] = set()
        self.rerank_min = rerank_min  # se definido (com reranker), o filtro de relevância passa a ser o score do cross-encoder
        if (method == "dense" or "dense" in hybrid_members) and dense_encoder is None:
            raise ValueError("o método 'dense' exige `dense_encoder` (ex.: rag_cambio.dense.fastembed_encoder())")

        self.context_title = context_title  # inclui o título do documento no texto indexado (BM25, TF-IDF, denso)
        prefix = (lambda c: f"{c.title}. ") if context_title else (lambda c: "")
        texts = [f"{prefix(c)}{c.section}. {c.section}. {c.text}" for c in chunks]

        # --- TF-IDF (unigramas + bigramas) ---
        self._vectorizer = TfidfVectorizer(analyzer=_with_bigrams, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(texts)

        # --- vocabulário de unigramas, IDF e conjuntos de termos por trecho (cobertura) ---
        self._token_sets = [set(analyze(f"{c.section} {c.text}")) for c in chunks]
        df = Counter(t for tokens in self._token_sets for t in tokens)
        n = len(chunks)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self._unknown_idf = math.log(1 + n) + 1

        # --- BM25 ---
        self._counter = CountVectorizer(analyzer=analyze)
        counts = self._counter.fit_transform(texts).tocsc()
        self._bm25_tf = counts
        self._doc_len = np.asarray(counts.sum(axis=1)).ravel()
        self._avg_len = float(self._doc_len.mean()) or 1.0
        doc_freq = np.asarray((counts > 0).sum(axis=0)).ravel()
        self._bm25_idf = np.log(1 + (n - doc_freq + 0.5) / (doc_freq + 0.5))
        self._term_index = self._counter.vocabulary_

        # --- LSA: SVD truncado sobre a matriz TF-IDF ---
        dims = max(2, min(lsa_dims, n - 1, self._matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=dims, random_state=0)
        self._doc_emb = l2_normalize(self._svd.fit_transform(self._matrix))

        # --- denso (opcional): embeddings multilíngues dos trechos ---
        self._dense_emb = l2_normalize(np.asarray(dense_encoder(texts))) if dense_encoder else None

    # ------------------------------------------------------------------ scores
    def _tfidf_scores(self, query: str) -> np.ndarray:
        return linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()

    def _bm25_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        norm = self.bm25_k1 * (1 - self.bm25_b + self.bm25_b * self._doc_len / self._avg_len)
        for term in set(analyze(query)):
            j = self._term_index.get(term)
            if j is None:
                continue
            column = self._bm25_tf[:, j]
            rows, tf = column.indices, column.data
            scores[rows] += self._bm25_idf[j] * tf * (self.bm25_k1 + 1) / (tf + norm[rows])
        return scores

    def _lsa_scores(self, query: str) -> np.ndarray:
        vec = self._vectorizer.transform([query])
        if vec.nnz == 0:
            return np.zeros(len(self.chunks))
        emb = l2_normalize(self._svd.transform(vec))
        return (self._doc_emb @ emb.ravel()).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._encoder is None or self._dense_emb is None:
            raise ValueError("método 'dense' indisponível: nenhum encoder configurado")
        encode = self._query_encoder
        assert encode is not None
        q = l2_normalize(np.asarray(encode([query])))
        return (self._dense_emb @ q.ravel()).ravel()

    def scores(self, query: str, method: str) -> np.ndarray:
        """Score por trecho para um método puro (tfidf, bm25, lsa ou dense)."""
        return {"tfidf": self._tfidf_scores, "bm25": self._bm25_scores, "lsa": self._lsa_scores,
                "dense": self._dense_scores}[method](query)

    @staticmethod
    def _ranking(scores: np.ndarray, floor: float = 0.0) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if scores[i] > floor]

    def rank(self, query: str, method: str | None = None, n: int = 10) -> list[tuple[int, float]]:
        """Devolve até `n` pares (índice do trecho, score) pelo método escolhido, sem filtro de relevância."""
        method = method or self.method
        if method == "hybrid":
            fused = reciprocal_rank_fusion(
                [self._ranking(self.scores(query, m)) for m in self.hybrid_members], k=self.rrf_k
            )
            ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        else:
            s = self.scores(query, method)
            ordered = [(i, float(s[i])) for i in self._ranking(s)]
        if self.reranker is not None and ordered:
            head, tail = ordered[: max(self.rerank_top, n)], ordered[max(self.rerank_top, n):]
            new = self.reranker(query, [self.chunks[i].text for i, _ in head])
            head = sorted(((i, float(sc)) for (i, _), sc in zip(head, new)), key=lambda kv: (-kv[1], kv[0]))
            self._reranked = {i for i, _ in head}
            ordered = head + tail
        return ordered[:n]

    # ---------------------------------------------------------------- cobertura
    def _coverage(self, query_tokens: list[str], chunk_index: int) -> float:
        """Fração do peso (IDF) dos termos da pergunta que aparece no trecho.

        Termos inexistentes na base ("bolo", "cenoura") pesam o máximo; por isso perguntas fora
        do escopo ficam com cobertura baixa mesmo que uma palavra comum coincida.
        """
        if not query_tokens:
            return 0.0
        total = covered = 0.0
        for t in set(query_tokens):
            weight = self._idf.get(t, self._unknown_idf)
            total += weight
            if t in self._token_sets[chunk_index]:
                covered += weight
        return covered / total

    # -------------------------------------------------------------------- busca
    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.05,
        min_coverage: float = 0.6,
        method: str | None = None,
        mmr_lambda: float | None = None,
        pool: int = 20,
    ) -> list[Hit]:
        """Top-k trechos que passam no filtro de relevância (cosseno >= min_score e cobertura >= min_coverage).

        Com `mmr_lambda` (0 a 1), reordena o topo por Maximal Marginal Relevance para reduzir redundância.
        """
        query_tokens = analyze(query)
        if not query_tokens:
            return []
        cosine = self._tfidf_scores(query)
        candidates = self.rank(query, method, n=pool if mmr_lambda is not None else max(k * 3, 10))
        if mmr_lambda is not None:
            candidates = self._mmr(candidates, k, mmr_lambda)

        hits: list[Hit] = []
        semantic_gate = self.reranker is not None and self.rerank_min is not None and method in (None, "hybrid", "dense") and mmr_lambda is None
        for index, rank_score in candidates:
            coverage = self._coverage(query_tokens, index)
            if semantic_gate:  # cross-encoder entende paráfrase; só os itens reranqueados têm score comparável
                accept = index in self._reranked and rank_score >= (self.rerank_min or 0.0)
            else:
                accept = cosine[index] >= min_score and coverage >= min_coverage
            if accept:
                hits.append(Hit(self.chunks[index], float(cosine[index]), coverage, float(rank_score)))
            if len(hits) == k:
                break
        return hits

    def _mmr(self, candidates: list[tuple[int, float]], k: int, lam: float) -> list[tuple[int, float]]:
        """Seleciona iterativamente o trecho com melhor equilíbrio entre relevância e novidade."""
        if not candidates:
            return []
        top = max(score for _, score in candidates) or 1.0
        remaining = list(candidates)
        selected: list[tuple[int, float]] = []
        while remaining and len(selected) < max(k * 3, 10):
            def mmr_value(item: tuple[int, float]) -> float:
                index, score = item
                relevance = score / top
                if not selected:
                    return relevance
                sims = [float(self._doc_emb[index] @ self._doc_emb[j]) for j, _ in selected]
                return lam * relevance - (1 - lam) * max(sims)

            best = max(remaining, key=mmr_value)
            selected.append(best)
            remaining.remove(best)
        return selected
