"""Ask a question against the document index and print the answer with sources.

Run with:  python query.py "your question here"
           python query.py            (then type your question)
"""

import sys

import config
from src.rag import build_store, query


def print_result(result):
    print(f"\nanswer:\n{result['answer']}\n")

    print("sources:")
    for chunk in result["sources"]:
        print(f"  [{chunk.source}]  {chunk.text.strip()[:120]}")
        if len(chunk.text.strip()) > 120:
            print(f"    ...")


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("question: ").strip()

    if not question:
        print("no question provided")
        return

    print("loading index...")
    store = build_store()

    print("generating answer...")
    result = query(question, store=store)
    print_result(result)


if __name__ == "__main__":
    main()
