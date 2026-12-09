"""Evaluate retrieval using source-document headings as ground truth."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from src.chunking import DocumentChunk, chunk_corpus, load_corpus, markdown_sections
from src.indexer import BM25Index, DenseIndex, OpenAIEmbedder
from src.search import SearchIndex, SearchResult


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Read the question format prepared in data/eval_queries.json."""
    questions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a nonempty JSON array of questions")
    for q in questions:
        if not isinstance(q.get("query"), str) or not q.get("relevant_sections"):
            raise ValueError("Each question requires query and relevant_sections")
    return questions


def relevant_chunk_ids(question: dict[str, Any], corpus: dict[str, str],
                       chunks: list[DocumentChunk]) -> set[str]:
    """Find relevant chunks using labeled answer spans.

Require full answer containment when answer_text is provided.
Otherwise, fall back to section overlap.
"""
    source_spans: list[tuple[str, int, int, bool]] = []
    for label in question["relevant_sections"]:
        name, heading = label["document"], label["heading"]
        if name not in corpus:
            raise ValueError(f"Missing labeled document: {name}")
        sections = [s for s in markdown_sections(corpus[name])
                    if s.headers and s.headers[-1] == heading]
        if len(sections) != 1:
            raise ValueError(f"Expected one heading {heading!r} in {name}; found {len(sections)}")
        section = sections[0]
        answer = label.get("answer_text")

        if answer:
            data = corpus[name].encode("utf-8")
            target = answer.encode("utf-8")
            start = data.find(target, section.start, section.end)

            if start == -1:
                raise ValueError(f"Answer text not found in {name}")

            source_spans.append((name, start, start + len(target), True))
        else:
            source_spans.append((name, section.start, section.end, False))
    matches = {
        chunk.chunk_id
        for chunk in chunks
        if any(
            chunk.parent_doc == name
            and (
                (
                    chunk.metadata["start_byte"] <= start
                    and chunk.metadata["end_byte"] >= end
                )
                if exact
                else (
                    chunk.metadata["start_byte"] < end
                    and chunk.metadata["end_byte"] > start
                )
            )
            for name, start, end, exact in source_spans
        )
    }
    if not matches:
        raise ValueError(f"No chunks matched the labels for {question.get('id', 'question')}")
    return matches


def metrics_at_k(results: list[SearchResult], relevant: set[str], k: int) -> dict[str, float]:
    """Calculate one query's hit, recall, and reciprocal rank at K."""
    if k < 1 or not relevant:
        raise ValueError("k must be positive and ground truth must not be empty")
    seen: set[str] = set()
    ranks = []
    for rank, result in enumerate(results[:k], start=1):
        ident = result.chunk.chunk_id
        if ident in relevant and ident not in seen:
            ranks.append(rank)
            seen.add(ident)
    return {"hit": float(bool(ranks)), "recall": len(seen) / len(relevant),
            "reciprocal_rank": 1.0 / ranks[0] if ranks else 0.0}


def evaluate(index: SearchIndex, chunks: list[DocumentChunk], corpus: dict[str, str],
             questions: list[dict[str, Any]], k: int = 5) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score every question; dense timings include the embedding API request."""
    if not questions:
        raise ValueError("At least one question is required")
    rows: list[dict[str, Any]] = []
    for question in questions:
        relevant = relevant_chunk_ids(question, corpus, chunks)
        start = time.perf_counter()
        results = index.search(question["query"], k)
        latency_ms = (time.perf_counter() - start) * 1000
        row = {"id": question.get("id"), "query": question["query"],
               "type": question.get("type"), "latency_ms": latency_ms,
               "results": [r.model_dump() for r in results],
               **metrics_at_k(results, relevant, k)}
        rows.append(row)
    latency = [row["latency_ms"] for row in rows]
    summary = {
        "hit_rate": float(np.mean([row["hit"] for row in rows])),
        "recall": float(np.mean([row["recall"] for row in rows])),
        "mrr": float(np.mean([row["reciprocal_rank"] for row in rows])),
        "average_ms": float(np.mean(latency)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
    }
    return summary, rows


def benchmark_all(corpus: dict[str, str], questions: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Run the four assignment configurations. Real API requests can incur costs."""
    chunks = {strategy: chunk_corpus(corpus, strategy) for strategy in ("small", "large", "structure")}
    embedder = OpenAIEmbedder()
    results: dict[str, Any] = {}
    configurations = [("BM25 (256)", "small", "bm25"), ("Dense (256)", "small", "dense"),
                      ("Dense (1024)", "large", "dense"), ("Dense (structure)", "structure", "dense")]
    for name, strategy, kind in configurations:
        selected = chunks[strategy]
        index = BM25Index(selected) if kind == "bm25" else DenseIndex(selected, embedder)
        summary, rows = evaluate(index, selected, corpus, questions, k)
        results[name] = {"summary": summary, "questions": rows}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Git documentation retrieval")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--questions", type=Path, default=Path("data/eval_queries.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()
    load_dotenv()
    corpus = load_corpus(args.corpus)
    questions = load_questions(args.questions)
    results = benchmark_all(corpus, questions, args.k)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({name: result["summary"] for name, result in results.items()}, indent=2))
    print(f"Detailed results saved to {args.output}")


if __name__ == "__main__":
    main()
