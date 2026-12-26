"""Detecção barata de idioma (português x inglês/espanhol) para recusar com mensagem clara.

Heurística de palavras funcionais; não substitui um detector real, mas evita que "What is PTAX?" seja
tratada como pergunta sem resposta quando o problema é só o idioma da base (português).
"""

from __future__ import annotations

import re

_EN = {"what", "is", "the", "are", "how", "does", "do", "of", "and", "why", "which", "between", "difference", "can", "when"}
_ES = {"qué", "es", "el", "los", "las", "cómo", "cuál", "cuáles", "una", "por", "diferencia", "entre", "del"}
_PT = {"o", "a", "os", "as", "é", "são", "que", "qual", "quais", "como", "por", "de", "do", "da", "dos", "das", "um", "uma", "entre", "diferença", "para", "em", "no", "na"}


def foreign_language(text: str) -> str | None:
    """Devolve "inglês"/"espanhol" se a pergunta parece estar nesse idioma, senão None."""
    words = re.findall(r"[a-záéíóúçãõâêôüñ]+", text.lower())
    pt = sum(w in _PT for w in words)
    en = sum(w in _EN for w in words)
    es = sum(w in _ES for w in words)
    if en >= 2 and en > pt:
        return "inglês"
    if es >= 2 and es > pt:
        return "espanhol"
    return None
