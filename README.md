# Semantic Search Benchmarker

## Project Overview

This project compares traditional BM25 keyword search and dense vector search using Git technical documentation. The goal is to evaluate how different retrieval methods and chunking strategies affect retrieval accuracy, ranking quality, and query latency.

**Live Application:** https://semantic-search-benchmarkerx.streamlit.app

## Architecture

```mermaid
flowchart TD
    A[Git Markdown Documentation] --> B[Chunking Engine]
    B --> C[Fixed-Size Chunking]
    B --> D[Structure-Aware Chunking]
    C --> E[BM25 Index]
    C --> F[Dense Vector Index]
    D --> F
    F --> G[OpenAI Embeddings + ChromaDB]
    E --> H[Unified Search Interface]
    G --> H
    H --> I[Benchmark Evaluator]
    J[Evaluation Dataset] --> I
    H --> K[Streamlit Dashboard]
    I --> K
```

## Project Structure

```text
semantic-search-benchmarker/
├── corpus/
├── data/
│   └── eval_queries.json
├── src/
│   ├── chunking.py
│   ├── indexer.py
│   ├── search.py
│   ├── benchmarker.py
│   ├── app.py
│   └── requirements.txt
├── tests/
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_benchmarks.py
├── ai_prompt_log.md
├── pyproject.toml
└── README.md
```

## Technologies

- Python 3.11 and uv
- Pydantic
- ChromaDB
- OpenAI text-embedding-3-small
- BM25 (rank-bm25)
- tiktoken
- Streamlit
- pytest

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/yuzu-404/semantic-search-benchmarker.git
cd semantic-search-benchmarker
```

Install dependencies:

```bash
uv python pin 3.11
uv sync
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key
```

## Corpus and Evaluation Dataset

The corpus contains 13 nonempty Markdown documents covering Git commands, branches, remote repositories, merge conflicts, and other Git concepts.

The evaluation dataset contains 15 manually labeled queries, including 8 exact-keyword queries and 7 conceptual queries.

Ground-truth labels use document names, section headings, and specific answer text instead of fixed chunk IDs. This allows the same queries to be evaluated across different chunking strategies.

### Chunking Configurations

| Strategy | Chunk Size | Overlap |
|---|---:|---:|
| Fixed Small | 256 tokens | 32 tokens |
| Fixed Large | 1024 tokens | 128 tokens |
| Structure-Aware | Markdown sections | None |

The structure-aware chunker preserves fenced code blocks and Markdown heading hierarchy.

## Empirical Benchmark Results

The following results were measured on Streamlit Community Cloud on December 8, 2026, using 15 evaluation queries and K = 5.

| Configuration | Hit Rate@5 | Recall@5 | MRR@5 | Avg. Latency (ms) |
|---|---:|---:|---:|---:|
| BM25 (256) | 0.8667 | 0.8667 | 0.6356 | 0.7885 |
| Dense (256) | 0.7333 | 0.7333 | 0.5000 | 237.5619 |
| Dense (1024) | 0.9333 | 0.9333 | 0.7778 | 179.7687 |
| Dense (Structure) | 0.7333 | 0.7333 | 0.3356 | 179.5868 |

### Engineering Reflection

Based on the benchmark results, dense retrieval with 1024-token chunks achieved the highest Hit Rate and MRR. One possible reason is that larger chunks provide more surrounding context for the embedding model. However, structure-aware chunking did not perform as well as I expected. This shows that preserving document structure does not necessarily guarantee better retrieval quality.

BM25 achieved a relatively high Hit Rate while having significantly lower query latency. Dense retrieval requires an additional embedding API request, which contributes to its higher latency. Based on these results, I would consider BM25 when speed and exact keyword matching are important, while dense retrieval may be more useful for conceptual queries. These findings are limited to the selected corpus and evaluation dataset.

## Running the Application

```bash
uv run python -m streamlit run src/app.py
```

The application provides two modes:

- Live Search: Side-by-side comparison of BM25 and dense vector search with relevance scores and highlighted keywords.
- Benchmark Dashboard: Retrieval metrics, latency charts, and individual query failure analysis.

The benchmark can also be executed from the terminal:

```bash
uv run python -m src.benchmarker --k 5
```

## Automated QA Testing

```bash
uv run pytest -v
```

All five required tests passed:

- Chunk overlap integrity
- Markdown code fence preservation
- Exact keyword retrieval
- Semantic retrieval with no shared keyword tokens
- Benchmark metric calculation

The semantic retrieval test requires a valid OpenAI API key.

## AI Code Audit

The initial implementation was generated using an AI coding assistant and manually reviewed before building the dashboard.

Two major issues were identified and fixed:

1. **Ground-truth mapping:** The original implementation counted any chunk overlapping a relevant section. I updated it to require the labeled answer text to be fully contained within the chunk. All 45 query-strategy combinations passed validation.

2. **Unicode corruption:** Fixed-size token boundaries could split multibyte characters. I adjusted the byte boundaries to preserve complete characters and removed silent decoding error replacement. Unicode reconstruction and duplicate chunk checks passed for the tested zero-overlap examples.

I also reviewed cosine distance conversion, BM25 tokenization, MRR calculation, and code fence handling.

Fixed-size chunking can still split code fences, and Unicode boundary adjustments may affect exact token overlap. These are documented limitations.

See [ai_prompt_log.md](ai_prompt_log.md) for the original prompt, audit findings, and before-and-after code changes.