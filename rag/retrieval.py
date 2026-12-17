"""Steps 4 and 5 of the RAG pipeline: store the vectors, then retrieve chunks.

VectorStore keeps, for every chunk, its text, metadata and vector, and saves
them to one JSON file, so the index survives a restart. No vector database
is used: with a few hundred chunks, comparing the query against every
vector is fast enough and easy to explain.

Retrieval:
  1. Embed the question.
  2. Score every chunk by cosine similarity (vectors are normalised, so this
     is the dot product).
  3. Drop chunks below `min_score`.
  4. Pick `k` chunks with MMR (Maximal Marginal Relevance): each pick balances
     "close to the question" against "different from chunks already picked",
     so three near-copies of the same paragraph do not crowd out a second
     useful fact. `mmr_lambda=1` gives plain top-k by similarity.

KnowledgeBase ties the pipeline together: load -> chunk -> embed -> store,
and search.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.chunking import chunk_blocks, clean_source_name, text_for_embedding
from rag.document_loader import load_document


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.items: list[dict] = []  # each: {"id", "source", "section", "text", "vector"}
        if path and path.exists():
            self.items = json.loads(path.read_text(encoding="utf-8"))

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.items, ensure_ascii=False), encoding="utf-8")

    def remove_source(self, source: str) -> None:
        self.items = [i for i in self.items if i["source"] != source]

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.items.append({**chunk, "vector": vector})

    def sources(self) -> dict[str, int]:
        """Document name -> number of chunks."""
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item["source"]] = counts.get(item["source"], 0) + 1
        return counts

    def search(self, query_vector: list[float], k: int = 3, min_score: float = 0.0,
               mmr_lambda: float = 0.7, candidates: int = 10) -> list[dict]:
        scored = sorted(
            ({**item, "score": dot(query_vector, item["vector"])} for item in self.items),
            key=lambda item: item["score"],
            reverse=True,
        )
        pool = [item for item in scored[:candidates] if item["score"] >= min_score]
        picked: list[dict] = []
        while pool and len(picked) < k:
            def mmr(item):
                redundancy = max((dot(item["vector"], p["vector"]) for p in picked), default=0.0)
                return mmr_lambda * item["score"] - (1 - mmr_lambda) * redundancy
            best = max(pool, key=mmr)
            picked.append(best)
            pool.remove(best)
        return [{key: value for key, value in item.items() if key != "vector"} for item in picked]


class KnowledgeBase:
    """The university knowledge base: index documents, then search them."""

    def __init__(self, embedder, store: VectorStore, chunk_size: int = 500, overlap: int = 100):
        self.embedder = embedder
        self.store = store
        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_document(self, filename: str, data: bytes) -> list[dict]:
        """Load, chunk, embed and store one document. Re-uploading a file replaces its old chunks."""
        source = clean_source_name(filename)
        blocks = load_document(source, data)
        chunks = chunk_blocks(blocks, source, self.chunk_size, self.overlap)
        if not chunks:
            raise ValueError(f"no text found in {source}")
        vectors = self.embedder.embed_documents([text_for_embedding(c) for c in chunks])
        self.store.remove_source(source)
        self.store.add(chunks, vectors)
        self.store.save()
        return chunks

    def is_empty(self) -> bool:
        return not self.store.items

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[dict]:
        return self.store.search(self.embedder.embed_query(query), k=k, min_score=min_score)
