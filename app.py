"""Streamlit web interface for the RAG document-search app."""

import streamlit as st
import os
import config
from src.rag import build_store
from src.vectorstore import VectorStore
from src.generation import answer_question

st.set_page_config(page_title="RAG Document Search", layout="wide")
st.title("RAG Document Search")

# --- Sidebar: file upload and index management ---
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload files",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploaded:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        for f in uploaded:
            path = os.path.join(config.DATA_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to {config.DATA_DIR}/")

    st.divider()
    if st.button("Build / rebuild index"):
        import shutil
        if os.path.isdir(config.INDEX_DIR):
            shutil.rmtree(config.INDEX_DIR)
        with st.spinner("Indexing documents..."):
            st.session_state.store = build_store()
        st.success("Index built.")

# --- Load store once per session ---
if "store" not in st.session_state:
    try:
        st.session_state.store = VectorStore.load(config.INDEX_DIR)
    except Exception:
        st.session_state.store = None

store = st.session_state.store

if store is None:
    st.info("Upload some documents in the sidebar, then click **Build / rebuild index**.")
    st.stop()

sources = sorted(set(c.source for c in store.chunks))
st.caption(f"Index loaded — {len(store.chunks)} chunks from: {', '.join(sources)}")

# --- Chat interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if "sources" in msg:
            with st.expander("Sources"):
                for chunk in msg["sources"]:
                    st.markdown(f"**{chunk.source}** (chunk {chunk.index})")
                    st.text(chunk.text)

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = answer_question(store, question)
        st.markdown(result["answer"])
        with st.expander("Sources"):
            for chunk in result["sources"]:
                st.markdown(f"**{chunk.source}** (chunk {chunk.index})")
                st.text(chunk.text)

    st.session_state.messages.append({
        "role": "assistant",
        "text": result["answer"],
        "sources": result["sources"],
    })
