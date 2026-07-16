"""Build a FAISS index from the documents in data/ and save it to index/.

Run with:  python build_index.py
"""

import os

import config
from src.ingest import load_documents, recursive_split
from src.embeddings import Embeddings
from src.vectorstore import VectorStore


def main():
    docs = load_documents(config.DATA_DIR)
    if not docs:
        print(f"no documents found in {config.DATA_DIR}/")
        return

    chunks = []
    for name, text in docs:
        chunks.extend(
            recursive_split(text, source=name)
        )
    print(f"loaded {len(docs)} document(s), {len(chunks)} chunks")

    embed = Embeddings()
    vectors = embed.embed_documents([c.text for c in chunks])

    store = VectorStore()
    store.add(chunks, vectors)
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    store.save(config.INDEX_DIR)
    print(f"index saved to {config.INDEX_DIR}/ ({store.index.ntotal} vectors)")


if __name__ == "__main__":
    main()
