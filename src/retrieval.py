"""Retrieval strategies over a built vector store."""

from __future__ import annotations

import config
from .embeddings import Embeddings
from .vectorstore import VectorStore

_REWRITE_PROMPT = (
    "You are helping a search system. Rewrite the user's question into "
    "up to 3 different versions that a retrieval engine could match well. "
    "Return only the rewrites, one per line, no numbering or extra text.\n\n"
    "Question: {q}"
)


def basic_retrieve(store, question, k=config.TOP_K, embedder=None, min_chunk_len=50):
    embedder = embedder or Embeddings()
    vec = embedder.embed(question)
    results = store.search(vec, k=k * 6)
    return [(chunk, dist) for chunk, dist in results if len(chunk.text) >= min_chunk_len][:k]


def _rewrite_queries(question, model, n=3):
    import ollama

    out = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": _REWRITE_PROMPT.format(q=question)}],
    )
    text = out["message"]["content"]
    lines = [line.strip(" -0123456789.") for line in text.splitlines()]
    return [line for line in lines if line][:n]


def multi_query_retrieve(store, question, k=config.TOP_K, model=config.CHAT_MODEL):
    queries = [question] + _rewrite_queries(question, model)
    ranked = {}
    for q in queries:
        vec = Embeddings().embed(q)
        for rank, (chunk, _) in enumerate(store.search(vec, k=k)):
            ranked.setdefault(chunk.index, (chunk, rank))

    fused = sorted(ranked.values(), key=lambda pair: pair[1])
    return [chunk for chunk, _ in fused[:k]]
