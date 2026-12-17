"""Step 3 of the RAG pipeline: turn text into vectors with an embedding model.

The openai client library is used only to send the request to an
OpenAI-compatible /embeddings endpoint. With Ollama the model is
`nomic-embed-text`; with OpenAI it could be `text-embedding-3-small`.

nomic-embed-text was trained with task prefixes: documents are embedded as
"search_document: ..." and questions as "search_query: ...". The prefixes
are added automatically for nomic models and can be changed in .env.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

BATCH_SIZE = 32


@dataclass
class EmbeddingSettings:
    api_key: str
    base_url: str | None
    model: str
    document_prefix: str
    query_prefix: str

    @classmethod
    def from_env(cls) -> "EmbeddingSettings":
        load_dotenv()
        model = os.getenv("EMBED_MODEL", "nomic-embed-text")
        nomic = "nomic" in model.lower()
        return cls(
            api_key=os.getenv("EMBED_API_KEY") or os.getenv("LLM_API_KEY", "ollama"),
            base_url=os.getenv("EMBED_BASE_URL") or os.getenv("LLM_BASE_URL") or None,
            model=model,
            document_prefix=os.getenv("EMBED_DOCUMENT_PREFIX", "search_document: " if nomic else ""),
            query_prefix=os.getenv("EMBED_QUERY_PREFIX", "search_query: " if nomic else ""),
        )


def make_embedding_client(settings: EmbeddingSettings) -> OpenAI:
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


def normalize(vector: list[float]) -> list[float]:
    """Scale a vector to length 1, so cosine similarity becomes a plain dot product."""
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else vector


class Embedder:
    """Embeds documents and queries with the same model, in batches."""

    def __init__(self, client, model: str, document_prefix: str = "", query_prefix: str = ""):
        self.client = client
        self.model = model
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            response = self.client.embeddings.create(model=self.model, input=batch)
            # the API may return items out of order; each item carries its index
            for item in sorted(response.data, key=lambda d: d.index):
                vectors.append(normalize(list(item.embedding)))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]
