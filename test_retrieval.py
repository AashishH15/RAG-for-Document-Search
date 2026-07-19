"""Quick check that retrieval works against a built index.

Run with:  python test_retrieval.py
Requires index/ to exist (run build_index.py first).
"""

import config
from src.vectorstore import VectorStore
from src.retrieval import basic_retrieve, multi_query_retrieve

QUESTIONS = [
    "what is rag and how does it work",
    "why run models on your own machine",
    "how do citations make answers trustworthy",
]


def main():
    store = VectorStore.load(config.INDEX_DIR)
    if not store.chunks:
        print(f"no index found in {config.INDEX_DIR}/ - run build_index.py first")
        return

    for q in QUESTIONS:
        print(f"\nquestion: {q}")
        for chunk, dist in basic_retrieve(store, q, k=2):
            print(f"  {round(dist, 2)}  {chunk.source}  {chunk.text[:55]}")
        print("  multi-query:")
        for chunk in multi_query_retrieve(store, q, k=2):
            print(f"    {chunk.source}  {chunk.text[:55]}")


if __name__ == "__main__":
    main()
