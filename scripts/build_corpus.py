"""Baixa documentos públicos do marco cambial e os converte em markdown com seções.

Fontes: Câmara dos Deputados (texto da Lei 14.286/2021) e Banco Central do Brasil (voto da
Resolução BCB 277, texto técnico de simplificação e apresentações institucionais).
Uso: python scripts/build_corpus.py   (requer `pdftotext`, do pacote poppler-utils)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs_bcb"
CACHE = ROOT / ".cache_pdf"

SOURCES = [
    ("lei_14286_2021", "Lei 14.286/2021 (novo marco cambial)", "lei",
     "https://www2.camara.leg.br/legin/fed/lei/2021/lei-14286-29-dezembro-2021-792180-normaatualizada-pl.pdf"),
    ("voto_bcb_241_2022", "Voto BCB 241/2022 (Resolução BCB 277)", "voto",
     "https://normativos.bcb.gov.br/Votos/BCB/2022241/Voto_do_BC_241_2022.pdf"),
    ("bcb_simplificacao_cambio", "BCB - Medidas de simplificação na área de câmbio", "paginas",
     "https://www.bcb.gov.br/content/estabilidadefinanceira/politica_cambial/texto_tecnico/Medidas_Simplificacao_Area_de_Cambio.pdf"),
    ("bcb_enaex_lei_cambial", "BCB - Lei Cambial (ENAEX, nov/2022)", "paginas",
     "https://www.bcb.gov.br/conteudo/home-ptbr/TextosApresentacoes/Lei%20Cambial%20-%20ENAEX%20-18.11.pdf"),
    ("bcb_500_dias_lei_cambial", "BCB - 500 dias da Lei 14.286 (mai/2024)", "paginas",
     "https://www.bcb.gov.br/conteudo/home-ptbr/TextosApresentacoes/Apontamentos_RCN_Nova_Lei_Cambial_8_5_2024.pdf"),
]

NOISE = re.compile(r"(Documento assinado com certificação|^\s*Voto 241/2022|^\s*\d+\s*$|CÂMARA DOS DEPUTADOS|Centro de Documentação)")


def fetch(slug: str, url: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / f"{slug}.pdf"
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "application/pdf,*/*"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if not data.startswith(b"%PDF"):
            raise RuntimeError(f"{url} não devolveu um PDF")
        dest.write_bytes(data)
    return dest


def pdf_text(pdf: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout


def clean(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if not NOISE.search(ln)]
    joined = "\n".join(lines)
    joined = re.sub(r"-\n(?=[a-zà-ú])", "", joined)  # hifenização no fim da linha
    return re.sub(r"\n{3,}", "\n\n", joined)


def unwrap(block: str) -> str:
    return re.sub(r"[ \t]*\n(?!\s*(?:[IVX]+\s*[-–.]|[a-z]\)|§|Parágrafo|[•\-]))", " ", block).strip()


def by_regex(title: str, text: str, pattern: str, label) -> str:
    parts = re.split(pattern, text, flags=re.M)
    out = [f"# {title}\n"]
    head = unwrap(parts[0])
    if head:
        out.append(f"## Ementa\n\n{head}\n")
    for i in range(1, len(parts), 2):
        out.append(f"## {label(parts[i])}\n\n{unwrap(parts[i + 1])}\n")
    return "\n".join(out)


def by_pages(title: str, raw: str) -> str:
    out = [f"# {title}\n"]
    for n, page in enumerate(raw.split("\f"), 1):
        body = unwrap(clean(page))
        if len(body) > 80:
            out.append(f"## Página {n}\n\n{body}\n")
    return "\n".join(out)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    manifest = []
    for slug, title, kind, url in SOURCES:
        raw = pdf_text(fetch(slug, url))
        if kind == "lei":
            md = by_regex(title, clean(raw), r"^(Art\. \d+(?:[º°]|-[A-Z])?)\.?\s", lambda s: s.replace("°", "º"))
        elif kind == "voto":
            cleaned = clean(raw)
            cut = cleaned.index("RESOLUÇÃO BCB Nº")  # a minuta da Resolução vem como anexo ao voto
            md = by_regex(title, cleaned[:cut], r"^(\d{1,3})\.\s{2,}", lambda s: f"Voto, item {s}")
            annex = by_regex("anexo", cleaned[cut:], r"^(Art\. \d+(?:[º°]|-[A-Z])?)\.?\s", lambda s: f"Resolução BCB (minuta), {s.replace('°', 'º')}")
            md += "\n" + annex.split("\n", 1)[1]
        else:
            md = by_pages(title, raw)
        md += f"\n\n_Fonte: {url}_\n"
        (OUT / f"{slug}.md").write_text(md, encoding="utf-8")
        print(f"{slug}: {len(md.split())} palavras, {md.count(chr(10) + '## ')} seções")
        manifest.append({"slug": slug, "url": url, "sha256_md": hashlib.sha256(md.encode()).hexdigest(), "secoes": md.count("\n## ")})
    (ROOT / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
