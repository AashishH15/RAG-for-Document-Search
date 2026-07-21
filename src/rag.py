"""End-to-end RAG flow: index -> retrieve -> generate."""

from __future__ import annotations

import os

import config
from .embeddings import Embeddings
from .ingest import load_documents, recursive_split
from .vectorstore import VectorStore
from .generation import answer_question


def build_store(data_dir=config.DATA_DIR, index_dir=config.INDEX_DIR):
    """Build (or reload) the vector store from documents on disk."""
    if os.path.isdir(index_dir) and os.path.exists(os.path.join(index_dir, "index.faiss")):
        return VectorStore.load(index_dir)

    docs = load_documents(data_dir)
    if not docs:
        raise FileNotFoundError(f"no documents found in {data_dir}/")

    chunks = []
    for name, text in docs:
        chunks.extend(recursive_split(text, source=name))

    embed = Embeddings()
    vectors = embed.embed_documents([c.text for c in chunks])

    store = VectorStore()
    store.add(chunks, vectors)
    os.makedirs(index_dir, exist_ok=True)
    store.save(index_dir)
    return store


def query(question, store=None, **kwargs):
    """Ask a question against the corpus and return the answer dict.

    Loads (or builds) the index if no store is provided.
    """
    if store is None:
        store = build_store()
    return answer_question(store, question, **kwargs)
