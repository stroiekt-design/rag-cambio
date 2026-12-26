"""Ingestão de corpus próprio: HTML, PDF, subpastas e arquivos ruins."""
import pytest

from rag_cambio.ingest import build_chunks, html_to_markdown
from rag_cambio.pipeline import RagPipeline

pytest.importorskip("bs4")
pytest.importorskip("pypdf")


def mini_pdf(text: str) -> bytes:
    """PDF mínimo de 1 página com texto selecionável (sem dependências)."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs[3] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return bytes(out)


def test_html_vira_markdown_sem_menu_nem_script():
    md = html_to_markdown("<nav>menu</nav><h1>Política</h1><p>O prazo é de 30 dias.</p><script>x=1</script>")
    assert "# Política" in md and "30 dias" in md and "menu" not in md and "x=1" not in md


def test_indexa_html_pdf_md_e_subpastas(tmp_path):
    (tmp_path / "a.md").write_text("# Guia\n\nA PTAX é a taxa média do dia.", encoding="utf-8")
    (tmp_path / "b.html").write_text("<h1>Prazo</h1><p>O prazo de liquidação é D+2.</p>", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(mini_pdf("Limite de exposicao cambial por cliente"))
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.md").write_text("Documento homonimo em subpasta sobre custodia.", encoding="utf-8")
    assert {c.source for c in build_chunks(tmp_path)} == {"a.md", "b.html", "c.pdf"}
    fontes = {c.source for c in build_chunks(tmp_path, recursive=True)}
    assert "sub/a.md" in fontes and "a.md" in fontes  # homônimos não se confundem


def test_pdf_e_citado_com_pagina(tmp_path):
    (tmp_path / "politica.pdf").write_bytes(mini_pdf("O limite de exposicao cambial por cliente e revisado mensalmente"))
    ans = RagPipeline(tmp_path).ask("Qual o limite de exposicao cambial por cliente?")
    assert ans.citations and ans.citations[0].source == "politica.pdf" and "Página 1" in ans.citations[0].section


def test_arquivo_corrompido_nao_derruba_indexacao(tmp_path, caplog):
    (tmp_path / "ok.md").write_text("# T\n\nTexto valido sobre swap cambial.", encoding="utf-8")
    (tmp_path / "ruim.pdf").write_bytes(b"isto nao e um pdf")
    assert {c.source for c in build_chunks(tmp_path)} == {"ok.md"}
    assert "pulando" in caplog.text


def test_pasta_sem_texto_extraivel_falha_claro(tmp_path):
    (tmp_path / "vazio.md").write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError, match="Nenhum texto"):
        build_chunks(tmp_path)
