"""Split Markdown documentation into fixed-token or heading-based chunks."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tiktoken
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A searchable piece of a source document."""
    chunk_id: str
    content: str
    parent_doc: str
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Section:
    """Byte span of a Markdown heading and its directly following content."""
    start: int
    end: int
    headers: tuple[str, ...]


_HEADING = re.compile(r"^\s{0,3}(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def markdown_sections(text: str) -> list[Section]:
    """Find section byte spans without treating headings inside code as headings."""
    sections: list[Section] = []
    hierarchy: list[tuple[int, str]] = []
    position = start = 0
    active_fence: tuple[str, int] | None = None
    for line in text.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if active_fence is None:
                active_fence = (marker[0], len(marker))
            elif marker[0] == active_fence[0] and len(marker) >= active_fence[1]:
                active_fence = None
        heading = _HEADING.match(line) if active_fence is None and not fence else None
        if heading:
            if position > start:
                sections.append(Section(start, position, tuple(h for _, h in hierarchy)))
            level = len(heading.group(1))
            hierarchy = [(n, h) for n, h in hierarchy if n < level]
            hierarchy.append((level, heading.group(2).strip()))
            start = position
        position += len(line.encode("utf-8"))
    if position > start:
        sections.append(Section(start, position, tuple(h for _, h in hierarchy)))
    return sections


def _chunk(doc: str, data: bytes, start: int, end: int, headers: tuple[str, ...], strategy: str, token_count: int) -> DocumentChunk:
    # Token windows can start inside a multibyte character; see audit note.
    content = data[start:end].decode("utf-8")
    digest = hashlib.sha256(f"{doc}:{strategy}:{start}:{end}".encode()).hexdigest()[:20]
    return DocumentChunk(chunk_id=digest, content=content, parent_doc=doc, metadata={
        "headers": list(headers), "start_byte": start, "end_byte": end,
        "line_start": data[:start].count(b"\n") + 1,
        "line_end": data[:max(start, end - 1)].count(b"\n") + 1,
        "token_count": token_count, "strategy": strategy,
    })


class FixedSizeChunker:
    """Create overlapping token windows. Code fences may be split."""
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def split(self, text: str, parent_doc: str) -> list[DocumentChunk]:
        tokens = self.encoding.encode(text, disallowed_special=())
        data = text.encode("utf-8")
        offsets = [0]
        for token in tokens:
            offsets.append(offsets[-1] + len(self.encoding.decode_single_token_bytes(token)))
        spans = markdown_sections(text)
        chunks: list[DocumentChunk] = []
        step = self.chunk_size - self.chunk_overlap
        for i in range(0, len(tokens), step):
            stop = min(i + self.chunk_size, len(tokens))
            start_byte, end_byte = offsets[i], offsets[stop]
            while start_byte < len(data) and data[start_byte] & 0xC0 == 0x80:
                start_byte += 1

            while end_byte < len(data) and data[end_byte] & 0xC0 == 0x80:
                end_byte += 1

            if start_byte == end_byte:
                continue
            headers = next((s.headers for s in spans if s.start <= start_byte < s.end), ())
            chunks.append(_chunk(parent_doc, data, start_byte, end_byte, headers,
                                 f"fixed-{self.chunk_size}-{self.chunk_overlap}",
                                 len(self.encoding.encode(data[start_byte:end_byte].decode("utf-8"),disallowed_special=()))))
            if stop == len(tokens):
                break
        return chunks


class StructureAwareChunker:
    """Split at Markdown headings, keeping fenced code inside each section."""
    def __init__(self) -> None:
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def split(self, text: str, parent_doc: str) -> list[DocumentChunk]:
        data = text.encode("utf-8")
        chunks = []
        for section in markdown_sections(text):
            content = data[section.start:section.end].decode("utf-8")
            n = len(self.encoding.encode(content, disallowed_special=()))
            chunks.append(_chunk(parent_doc, data, section.start, section.end,
                                 section.headers, "structure", n))
        return chunks


def load_corpus(folder: Path) -> dict[str, str]:
    """Read Markdown files once, retaining filenames for stable labels."""
    documents = {path.name: path.read_text(encoding="utf-8")
                 for path in sorted(folder.glob("*.md")) if path.stat().st_size}
    if not documents:
        raise ValueError(f"No nonempty Markdown documents found in {folder}")
    return documents


def chunk_corpus(corpus: dict[str, str], strategy: str) -> list[DocumentChunk]:
    if strategy == "small":
        splitter = FixedSizeChunker(256, 32)
    elif strategy == "large":
        splitter = FixedSizeChunker(1024, 128)
    elif strategy == "structure":
        splitter = StructureAwareChunker()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return [chunk for name, text in corpus.items() for chunk in splitter.split(text, name)]
