"""Encoder denso opcional (fastembed + modelo multilíngue). Instalação: pip install "rag-cambio[dense]"."""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def fastembed_encoder(model: str = DEFAULT_MODEL):
    from fastembed import TextEmbedding

    m = TextEmbedding(model)

    def encode(texts: list[str]) -> np.ndarray:
        return np.vstack(list(m.embed(texts)))

    return encode
