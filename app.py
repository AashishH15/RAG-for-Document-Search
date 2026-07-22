"""Streamlit web interface for the RAG document-search app."""

import shutil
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

    if os.path.isdir(config.DATA_DIR):
        files = sorted(f for f in os.listdir(config.DATA_DIR)
                       if os.path.isfile(os.path.join(config.DATA_DIR, f)))
    else:
        files = []

    if files:
        st.subheader("In data/")
        for f in files:
            size = os.path.getsize(os.path.join(config.DATA_DIR, f))
            col_name, col_del = st.columns([5, 1])
            with col_name:
                st.caption(f"{f}  ({size:,} bytes)")
            with col_del:
                if st.button("x", key=f"del_{f}"):
                    os.remove(os.path.join(config.DATA_DIR, f))
                    if os.path.isdir(config.INDEX_DIR):
                        shutil.rmtree(config.INDEX_DIR)
                    st.session_state.store = None
                    st.rerun()
    else:
        st.caption("No documents yet.")

    st.divider()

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

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Build index"):
            if not files:
                st.warning("No documents to index.")
            else:
                if os.path.isdir(config.INDEX_DIR):
                    shutil.rmtree(config.INDEX_DIR)
                with st.spinner("Indexing..."):
                    st.session_state.store = build_store()
                st.success("Index built.")

    with col2:
        if st.button("Clear all"):
            if os.path.isdir(config.INDEX_DIR):
                shutil.rmtree(config.INDEX_DIR)
            if os.path.isdir(config.DATA_DIR):
                shutil.rmtree(config.DATA_DIR)
            st.session_state.store = None
            st.session_state.messages = []
            st.rerun()

# --- Load store once per session ---
if "store" not in st.session_state:
    try:
        st.session_state.store = VectorStore.load(config.INDEX_DIR)
    except Exception:
        st.session_state.store = None

store = st.session_state.store

if store is None or not store.chunks:
    st.info("Upload documents in the sidebar, then click **Build index**.")
    st.stop()

# Check if data/ has files not in the index
indexed_sources = set(c.source for c in store.chunks)
data_files = set(files)
stale = data_files - indexed_sources
if stale:
    st.warning(
        f"Some files are not indexed yet: {', '.join(sorted(stale))}. "
        "Click **Build index** to update."
    )

sources = sorted(indexed_sources)
st.caption(f"Index loaded — {len(store.chunks)} chunks from: {', '.join(sources)}")

# --- Chat interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        "Ask a question about your documents. The answer will include "
        "citations showing which files and chunks it came from."
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if "sources" in msg:
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(f"**{src.source}** (chunk {src.index})")
                    st.code(src.text, language=None)

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = answer_question(store, question)
        st.markdown(result["answer"])
        with st.expander("Sources"):
            for src in result["sources"]:
                st.markdown(f"**{src.source}** (chunk {src.index})")
                st.code(src.text, language=None)

    st.session_state.messages.append({
        "role": "assistant",
        "text": result["answer"],
        "sources": result["sources"],
    })
