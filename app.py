"""Interface web: `streamlit run app.py`."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_cambio.pipeline import RagPipeline  # noqa: E402

st.set_page_config(page_title="Assistente de Câmbio (RAG)", page_icon="💱")
st.title("💱 Assistente de Câmbio")
st.caption("Responde só com base nos documentos da pasta `docs/` e mostra de onde veio cada informação.")


@st.cache_resource
def load_pipeline(k: int) -> RagPipeline:
    return RagPipeline(Path(__file__).parent / "docs", k=k)


with st.sidebar:
    k = st.slider("Trechos recuperados (k)", 1, 8, 4)
    pipeline = load_pipeline(k)
    mode = pipeline.generator.mode
    st.write(f"**Modo:** {'Claude (API)' if mode == 'claude' else 'Offline (extrativo)'}")
    if mode == "offline":
        st.info("Defina `ANTHROPIC_API_KEY` para respostas escritas pelo Claude.")
    st.markdown("**Exemplos**")
    examples = ["Como é calculada a PTAX?", "O que é spread cambial?", "O que é um NDF?"]
    for example in examples:
        if st.button(example):
            st.session_state["question"] = example

question = st.text_input("Sua pergunta", key="question", placeholder="Ex.: O que é hedge cambial?")

if question:
    answer = pipeline.ask(question)
    if answer.refused:
        st.warning(answer.text)
    else:
        st.markdown(answer.text)
        st.subheader("Fontes")
        for c in answer.citations:
            with st.expander(f"[{c.number}] {c.source} — {c.section} (score {c.score})"):
                st.write(c.text)
