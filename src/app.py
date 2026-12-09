import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import html
import re
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.benchmarker import benchmark_all, load_questions
from src.chunking import load_corpus, chunk_corpus
from src.indexer import BM25Index, DenseIndex, OpenAIEmbedder, tokenize

load_dotenv()

st.set_page_config(
    page_title="Search Workbench",
    layout="wide"
)

st.title("Semantic Search Workbench")
st.caption("Git documentation retrieval and benchmarking")

corpus = load_corpus(Path("corpus"))


@st.cache_resource
def build_indexes(corpus, strategy):
    chunks = chunk_corpus(corpus, strategy)

    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, OpenAIEmbedder())

    return bm25, dense


def highlight_terms(content, query):
    terms = set(tokenize(query))

    return "".join(
        f"<mark>{html.escape(part)}</mark>"
        if part.lower() in terms
        else html.escape(part)
        for part in re.split(r"([a-zA-Z0-9_]+)", content)
    )


def display_results(results, query, score_label):
    if not results:
        st.info("No matching results.")
        return

    for rank, result in enumerate(results, start=1):
        with st.container(border=True):
            st.write(f"**Rank {rank} — {result.chunk.parent_doc}**")
            st.caption(f"{score_label}: {result.score:.4f}")

            content = highlight_terms(result.chunk.content, query)

            st.html(
    f'<div style="white-space: pre-wrap">{content}</div>'
)


search_tab, benchmark_tab = st.tabs(
    ["Live Search", "Benchmark Dashboard"]
)

with search_tab:
    query = st.text_input("Enter a technical query")

    strategy = st.selectbox(
        "Chunking strategy",
        ["small", "large", "structure"]
    )

    k = st.slider("Top K results", 1, 10, 5)

    if st.button("Search") and query.strip():
        with st.spinner("Searching..."):
            bm25, dense = build_indexes(corpus, strategy)

            bm25_results = bm25.search(query, k)
            dense_results = dense.search(query, k)

        left, right = st.columns(2)

        with left:
            st.subheader("BM25 Keyword Search")
            display_results(bm25_results, query, "BM25 score")

        with right:
            st.subheader("Dense Vector Search")
            display_results(dense_results, query, "Cosine similarity")

with benchmark_tab:
    st.subheader("Benchmark & Evaluation")

    benchmark_k = st.selectbox("Benchmark K", [3, 5, 10], index=1)

    if st.button("Run Benchmark"):
        questions = load_questions(Path("data/eval_queries.json"))

        with st.spinner("Running benchmark..."):
            results = benchmark_all(corpus, questions, benchmark_k)

        summary = pd.DataFrame({
            name: result["summary"]
            for name, result in results.items()
        }).T

        summary = summary.rename(columns={
            "hit_rate": "Hit Rate",
            "recall": "Recall",
            "mrr": "MRR",
            "average_ms": "Average Latency (ms)",
            "p50_ms": "P50 (ms)",
            "p95_ms": "P95 (ms)"
        })

        st.subheader("Benchmark Results")
        st.dataframe(summary.round(4))

        st.subheader("Retrieval Quality")
        st.bar_chart(summary[["Hit Rate", "Recall", "MRR"]],stack=False)
        st.subheader("Query Latency")
        st.bar_chart(summary[["Average Latency (ms)"]])
        st.subheader("Failure Analysis")
        st.caption("BM25 vs. Dense using the same 256-token chunks")

        failures = []

        for bm, dense in zip(
            results["BM25 (256)"]["questions"],
            results["Dense (256)"]["questions"]
        ):
            bm_rank = bm["reciprocal_rank"]
            dense_rank = dense["reciprocal_rank"]

            if bm_rank == dense_rank:
                continue

            if bm_rank > dense_rank:
                winner = "BM25"
                reason = "Keyword matching may capture technical terms better."
            else:
                winner = "Dense"
                reason = "Semantic matching may capture query meaning better."

            failures.append({
                "Query": bm["query"],
                "Type": bm["type"],
                "BM25 RR": round(bm_rank, 4),
                "Dense RR": round(dense_rank, 4),
                "Better Engine": winner,
                "Possible Explanation": reason
            })

        if failures:
            st.dataframe(pd.DataFrame(failures))
        else:
            st.info("Both engines achieved equal reciprocal ranks.")