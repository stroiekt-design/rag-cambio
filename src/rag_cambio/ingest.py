"""Leitura dos documentos e divisão em trechos (chunks) com metadados."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """Um trecho de documento que pode ser recuperado e citado."""

    id: int
    source: str  # nome do arquivo de origem
    section: str  # título da seção dentro do arquivo
    text: str
    title: str = ""  # título do documento (primeiro `# `); dá contexto ao indexar trechos de seções genéricas


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Divide um markdown em pares (título da seção, corpo).

    O título `#` vira o nome padrão para texto que vem antes do primeiro `##`.
    """
    title = ""
    current = ""
    body: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append((current or title, text))

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            body = []
            current = line[3:].strip()
        elif line.startswith("# "):
            title = line[2:].strip()
        else:
            body.append(line)
    flush()
    return sections


def _hard_split(unit: str, max_chars: int) -> list[str]:
    """Garante o limite duro: quebra por palavras e, se uma palavra exceder, por caracteres."""
    if len(unit) <= max_chars:
        return [unit]
    out: list[str] = []
    cur = ""
    for word in unit.split():
        while len(word) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.append(word[:max_chars])
            word = word[max_chars:]
        if cur and len(cur) + 1 + len(word) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def _split_long(text: str, max_chars: int) -> list[str]:
    """Quebra um texto longo em pedaços de até `max_chars`, respeitando parágrafos e frases."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    buf = ""
    for paragraph in re.split(r"\n\s*\n", text):
        # parágrafo muito grande: quebra por frases e, em último caso, por palavras/caracteres
        units = re.split(r"(?<=[.!?])\s+", paragraph) if len(paragraph) > max_chars else [paragraph]
        units = [u for unit in units for u in _hard_split(unit, max_chars)]
        for unit in units:
            if buf and len(buf) + len(unit) + 1 > max_chars:
                pieces.append(buf.strip())
                buf = ""
            buf = f"{buf}\n{unit}" if buf else unit
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def chunk_document(source: str, markdown: str, max_chars: int = 700, first_id: int = 0) -> list[Chunk]:
    """Transforma um documento em chunks, um ou mais por seção."""
    chunks: list[Chunk] = []
    next_id = first_id
    title_match = re.search(r"^# (.+)$", markdown, flags=re.M)
    doc_title = title_match.group(1).strip() if title_match else ""
    for section, body in split_sections(markdown):
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(id=next_id, source=source, section=section, text=piece, title=doc_title))
            next_id += 1
    return chunks


SUPPORTED = {".md", ".txt", ".html", ".htm", ".pdf"}


def html_to_markdown(html: str) -> str:
    """HTML -> markdown simples (títulos viram `#`), descartando scripts, estilos e menus."""
    from bs4 import BeautifulSoup  # extra opcional: pip install ".[ingest]"

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    lines: list[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td"]):
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt:
            continue
        lines.append(f"{'#' * int(el.name[1])} {txt}" if el.name[0] == "h" and el.name[1:].isdigit() else txt)
    return "\n\n".join(lines)


def pdf_to_markdown(path: Path) -> str:
    """Texto de PDF com texto selecionável, uma seção por página (`## Página N`). PDF escaneado exige OCR (fora do escopo)."""
    from pypdf import PdfReader  # extra opcional: pip install ".[ingest]"

    parts = []
    for n, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            parts.append(f"## Página {n}\n\n{text}")
    return "\n\n".join(parts)


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return pdf_to_markdown(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    return html_to_markdown(raw) if suffix in {".html", ".htm"} else raw


def build_chunks(docs_dir: str | Path, max_chars: int = 700, recursive: bool = False) -> list[Chunk]:
    """Lê `.md`, `.txt`, `.html` e `.pdf` de uma pasta (opcionalmente com subpastas) e devolve os chunks.

    A fonte citada é o caminho relativo à pasta, então documentos homônimos em subpastas não se confundem.
    Arquivos ilegíveis são pulados com aviso no log, sem derrubar a indexação dos demais.
    """
    folder = Path(docs_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Pasta de documentos não encontrada: {folder}")
    walk = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(p for p in walk if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError(f"Nenhum documento ({', '.join(sorted(SUPPORTED))}) em {folder}")
    chunks: list[Chunk] = []
    for path in files:
        try:
            text = read_document(path)
        except Exception as exc:  # noqa: BLE001 - um arquivo ruim não pode impedir o índice dos outros
            logging.getLogger("rag_cambio.ingest").warning("pulando %s: %s", path, exc)
            continue
        if text.strip():
            chunks.extend(chunk_document(str(path.relative_to(folder)), text, max_chars=max_chars, first_id=len(chunks)))
    if not chunks:
        raise ValueError(f"Nenhum texto extraível em {folder}")
    return chunks
