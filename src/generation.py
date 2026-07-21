"""Build the RAG prompt and call the Ollama chat model for an answer."""

from __future__ import annotations

import config
from .vectorstore import VectorStore
from .retrieval import basic_retrieve, multi_query_retrieve

_PROMPT = (
    "You are a helpful assistant that answers questions using only the provided "
    "context. If the context does not contain enough information, say so. "
    "Cite the source file for every fact you state.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def format_sources(chunks):
    """Turn a list of chunks into a context block with source tags."""
    blocks = []
    for chunk in chunks:
        blocks.append(f"[{chunk.source}]\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_prompt(question, chunks):
    return _PROMPT.format(
        context=format_sources(chunks),
        question=question,
    )


def generate_answer(question, chunks, model=config.CHAT_MODEL):
    """Call the Ollama chat model with the RAG prompt and return the answer."""
    import ollama

    prompt = build_prompt(question, chunks)
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp["message"]["content"].strip()


def answer_question(
    store: VectorStore,
    question: str,
    k: int = config.TOP_K,
    model: str = config.CHAT_MODEL,
    multi_query: bool = config.MULTI_QUERY,
):
    """Retrieve relevant chunks and generate a cited answer.

    Returns a dict with the answer text, the source chunks, and the prompt.
    """
    if multi_query:
        chunks = multi_query_retrieve(store, question, k=k, model=model)
    else:
        chunks = [chunk for chunk, _ in basic_retrieve(store, question, k=k)]

    answer = generate_answer(question, chunks, model=model)
    return {
        "answer": answer,
        "sources": chunks,
        "prompt": build_prompt(question, chunks),
    }
