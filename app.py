"""Chat interface: streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import requests
import streamlit as st

from unirag import config
from unirag.generate import answer, pages
from unirag.ingest import ingest
from unirag.retrieve import Retriever

st.set_page_config(page_title="UniRAG", page_icon="🎓")
st.title("UniRAG study assistant")
st.caption("Answers come only from the indexed university documents, and everything runs on this computer.")


@st.cache_resource(show_spinner="Loading the search index…")
def get_retriever() -> Retriever:
    return Retriever()


def show_sources(result: dict) -> None:
    if result["refused"]:
        return
    source = result["source"]
    if source is None:
        st.warning("No passage clearly supports this answer. Please check the documents below.")
    else:
        st.markdown(f'**Source:** {result["hits"][source]["title"]}, {pages(result["hits"][source])}')
    for i, hit in enumerate(result["hits"]):
        with st.expander(f'{"📌 " if i == source else ""}{hit["title"]}, {pages(hit)}'):
            st.caption(hit["section"])
            st.write(hit["text"])


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDF or HTML files", type=["pdf", "html"], accept_multiple_files=True)
    if uploads and st.button("Add to index"):
        for upload in uploads:
            (config.RAW_DIR / Path(upload.name).name).write_bytes(upload.getvalue())
        with st.spinner("Indexing…"):
            ingest()
        get_retriever.clear()
        st.success("Documents added.")
    for path in sorted(config.RAW_DIR.glob("*.*")):
        st.write("•", path.name)

history = st.session_state.setdefault("history", [])
for item in history:
    st.chat_message("user").write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["result"]["answer"])
        show_sources(item["result"])

if question := st.chat_input("For example: When can I repeat a semester?"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents…"):
                result = answer(question, get_retriever())
        except FileNotFoundError:
            st.error("There is no index yet. Run `python -m unirag.ingest` first.")
        except requests.RequestException:
            st.error(f"The local LLM is not reachable. Start Ollama and run `ollama pull {config.LLM_MODEL}`.")
        else:
            st.write(result["answer"])
            show_sources(result)
            history.append({"question": question, "result": result})
