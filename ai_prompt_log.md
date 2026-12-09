# AI Prompt Log

## Initial prompt

You are a Staff Information Retrieval and Search Engineer. I need a modular Python 3.11+ semantic search and evaluation pipeline that indexes technical Markdown documentation, evaluates multiple chunking strategies, and benchmarks dense vector retrieval against BM25 keyword search.

Requirements:
1. Ingestion & Chunking (src/chunking.py):
   - Implement `FixedSizeChunker(chunk_size: int, chunk_overlap: int)` that splits text on whitespace/tokens using `tiktoken`.

   - Implement `StructureAwareChunker()` that splits on Markdown headers (#, ##, ###) while preserving code blocks (```) intact inside their parent sections.

   - Each chunk must be a Pydantic model `DocumentChunk` with: chunk_id (str), content (str), metadata (dict with header hierarchy, line numbers), and parent_doc (str).

2. Dual Indexing (src/indexer.py):
   - Dense Vector Store: Use ChromaDB (or LanceDB/FAISS) to embed and store chunks using OpenAI's `text-embedding-3-small` or HuggingFace `all-MiniLM-L6-v2`. Normalize embeddings to unit length for cosine distance.

   - Sparse Keyword Index: Use `rank_bm25.BM25Okapi` with tokenized, lower-cased, punctuation-stripped text.

3. Benchmark Engine (src/benchmarker.py):
   - Ingest an evaluation dataset `eval_queries.json` with queries and target ground-truth chunk_ids or source header names.

   - Implement retrieval evaluation computing:

     - Hit Rate@K (fraction of queries where target chunk appears in top-K)

     - Recall@K

     - Mean Reciprocal Rank (MRR@K = average of 1 / rank of first relevant chunk)

     - Latency (p50 and p95 query latency in milliseconds)

   - Benchmark 4 configurations across the same dataset:
1. BM25 (Baseline)
2. Dense Vector (Small Chunks: 256 tokens)
3. Dense Vector (Large Chunks: 1024 tokens)
4. Dense Vector (Structure-Aware Chunking)
4. Clean Code Standards:
   - Typed functions, clear docstrings, and decoupled search interfaces returning a standardized `SearchResult` model.

Provide production-grade, well-commented code split into `chunking.py`, `indexer.py`, and `benchmarker.py`.


## AI Code Audit

### 1. Ground-truth mapping

**Problem:** The original code marked any chunk overlapping the labeled section as relevant, even if the chunk did not contain the actual answer. This could inflate retrieval metrics.

**Before:**

```python
chunk.metadata["start_byte"] < end
and chunk.metadata["end_byte"] > start
```

**After:**

```python
chunk.metadata["start_byte"] <= start
and chunk.metadata["end_byte"] >= end
```

**Fix:** I added `answer_text` to all 15 evaluation queries and updated the mapping logic to require the entire answer span to be contained in a relevant chunk.

**Verification:** Tested all 15 queries across three chunking strategies.

- Small chunks: 15/15 passed
- Large chunks: 15/15 passed
- Structure-aware: 15/15 passed

All 45 checks passed.

**Remaining limitation:** Other valid answer passages may not be included in the manually labeled ground truth.


### 2. Cosine distance and similarity

The draft converts Chroma's cosine distance into similarity using
`1 - distance`. This looks correct because a smaller distance should
produce a higher similarity score.

**Status:** Inspected; ranking still needs an automated test.


### 3. BM25 tokenization

The draft uses the same `tokenize()` function for both document text
and search queries.

**Status:** Inspected; still needs an automated test.


### 4. Code block slicing

The fixed-size chunker can split a Markdown code block across chunks.
The structure-aware chunker is designed to keep the block together.

**Status:** Fixed-size splitting was observed in a small example.
Structure-aware preservation still needs an automated test.


### 5. MRR calculation

The draft checks results within the first K positions and returns 0
when no relevant result is found.

**Status:** Inspected; still needs a test with known rankings.


### 6. Unicode character corruption

**Problem:** The fixed-size chunker could split a multibyte Unicode character between tokens. The decoder then replaced broken characters with � instead of preserving the original text.

**Before:**

```python
content = data[start:end].decode("utf-8", errors="replace")
```

**After:**

```python
while start_byte < len(data) and data[start_byte] & 0xC0 == 0x80:
    start_byte += 1

while end_byte < len(data) and data[end_byte] & 0xC0 == 0x80:
    end_byte += 1
```

```python
content = data[start:end].decode("utf-8")
```

**Fix:** I adjusted the byte boundaries to preserve complete Unicode characters, skipped empty chunks, removed silent error replacement, and recalculated the token count.

**Verification:** Before the fix, characters such as 🧪 and 🚀 were corrupted. After the fix, the original text was preserved, and the reconstruction and duplicate chunk checks passed with zero overlap.

**Trade-off:** Adjusting Unicode boundaries may slightly change the configured token size and overlap. Exact overlap with Unicode text still needs further testing.


### 7. Chroma type warnings

VS Code reported three Pylance warnings in `indexer.py`.

The first two appeared where embeddings were passed to Chroma.
The `normalize()` function returned a Python list, but Pylance
expected a compatible array type.

**Before:**
```python
def normalize(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    # ...
    return (values / lengths).tolist()
```

**After:**
```python
def normalize(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    # ...
    return values / lengths
```

The third warning said Chroma's returned distances could be `None`.
I added a check before using them:

```python
distances = found["distances"]

if distances is None:
    raise ValueError("Chroma did not return distances")
```

**Status:** Pylance warnings cleared. Runtime behavior still needs testing.