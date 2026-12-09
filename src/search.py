"""Shared interface and result model for retrieval engines."""

from typing import Protocol
from pydantic import BaseModel

from src.chunking import DocumentChunk


class SearchResult(BaseModel):
    """One ranked result; higher score means more relevant."""
    chunk: DocumentChunk
    score: float


class SearchIndex(Protocol):
    def search(self, query: str, k: int) -> list[SearchResult]: ...