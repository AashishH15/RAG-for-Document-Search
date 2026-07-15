"""FAISS vector store with on-disk persistence for chunks and their metadata."""

from __future__ import annotations

import json
import os

import faiss
import numpy as np

from .ingest import Chunk

_META_FILE = "metadata.json"


class VectorStore:
    def __init__(self, dimension=None):
        self.dimension = dimension
        self.index = None
        self.chunks = []

    def add(self, chunks, embeddings):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not embeddings:
            return

        matrix = np.asarray(embeddings, dtype="float32")
        if self.index is None:
            self.dimension = matrix.shape[1]
            self.index = faiss.IndexFlatL2(self.dimension)

        self.index.add(matrix)
        self.chunks.extend(chunks)

    def search(self, query_vector, k=5):
        if self.index is None or self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        vec = np.asarray([query_vector], dtype="float32")
        distances, indices = self.index.search(vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.chunks[idx], float(dist)))
        return results

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        meta = [
            {"text": c.text, "source": c.source, "index": c.index, "metadata": c.metadata}
            for c in self.chunks
        ]
        with open(os.path.join(folder, _META_FILE), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, folder):
        store = cls()
        index_path = os.path.join(folder, "index.faiss")
        meta_path = os.path.join(folder, _META_FILE)
        if os.path.exists(index_path):
            store.index = faiss.read_index(index_path)
            store.dimension = store.index.d
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            store.chunks = [
                Chunk(text=m["text"], source=m["source"], index=m["index"], metadata=m["metadata"])
                for m in meta
            ]
        return store
