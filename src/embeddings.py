"""Thin wrapper around Ollama's embedding endpoint."""

from __future__ import annotations

import config


class Embeddings:
    def __init__(self, model=config.EMBED_MODEL):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import ollama

            self._client = ollama.Client()
        return self._client

    def embed(self, text):
        resp = self.client.embed(model=self.model, input=text)
        return resp["embeddings"][0]

    def embed_documents(self, texts):
        if not texts:
            return []
        resp = self.client.embed(model=self.model, input=texts)
        return resp["embeddings"]
