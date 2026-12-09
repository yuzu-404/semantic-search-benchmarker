"""BM25 keyword and Chroma cosine-vector search implementations."""
from __future__ import annotations

import re
import uuid
from typing import Protocol, Sequence

import chromadb
import numpy as np
from openai import OpenAI
from src.search import SearchResult
from rank_bm25 import BM25Okapi

from src.chunking import DocumentChunk



def tokenize(text: str) -> list[str]:
    """Apply identical lowercase tokenization to documents and queries."""
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Index:
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        self.chunks = list(chunks)
        self.tokens = [tokenize(chunk.content) for chunk in self.chunks]
        self.index = BM25Okapi(self.tokens)

    def search(self, query: str, k: int) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be positive")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.index.get_scores(query_tokens)
        # Exclude documents with no matching term, even if their zero score
        # would outrank a negative BM25 score in a very small corpus.
        matches = [i for i, words in enumerate(self.tokens) if set(query_tokens) & set(words)]
        order = sorted(matches, key=lambda i: (-float(scores[i]), i))[:k]
        return [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in order]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """Request embeddings; OPENAI_API_KEY must be configured outside the code."""
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.client = OpenAI()
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def normalize(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """Normalize both document and query vectors before cosine lookup."""
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty, finite matrix of embeddings")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("A zero vector cannot be normalized")
    return values / lengths


class DenseIndex:
    """Use a separate ephemeral Chroma collection for each chunking setup."""
    def __init__(self, chunks: Sequence[DocumentChunk], embedder: Embedder) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedder = embedder
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            name="docs_" + uuid.uuid4().hex, metadata={"hnsw:space": "cosine"}
        )
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            vectors = normalize(embedder.embed([chunk.content for chunk in batch]))
            self.collection.add(ids=[chunk.chunk_id for chunk in batch], embeddings=vectors)

    def search(self, query: str, k: int) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be positive")
        if not query.strip():
            return []
        query_vector = normalize(self.embedder.embed([query]))
        found = self.collection.query(query_embeddings=query_vector,
                                      n_results=min(k, len(self.chunks)),
                                      include=["distances"])
        # Chroma returns cosine distance: smaller means closer. Similarity is 1 - distance.
        distances = found["distances"]

        if distances is None:
            raise ValueError("Chroma did not return distances")

        return [
            SearchResult(chunk=self.chunks[chunk_id], score=1.0 - float(distance))
            for chunk_id, distance in zip(found["ids"][0], distances[0])
        ]
