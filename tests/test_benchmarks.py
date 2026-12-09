from src.chunking import DocumentChunk
from src.search import SearchResult
from src.benchmarker import metrics_at_k


def test_metric_calculation():
    results = [
        SearchResult(
            chunk=DocumentChunk(
                chunk_id=chunk_id,
                content="Sample text",
                parent_doc="test.md"
            ),
            score=0.8
        )
        for chunk_id in ["A", "B", "C"]
    ]

    relevant = {"B", "C"}

    # First relevant result at rank 2
    metrics = metrics_at_k(results, relevant, 2)

    assert metrics["hit"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["reciprocal_rank"] == 0.5

    # Relevant results outside top K
    metrics = metrics_at_k(results, relevant, 1)

    assert metrics["hit"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0

    # All relevant results retrieved
    metrics = metrics_at_k(results, relevant, 3)

    assert metrics["hit"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["reciprocal_rank"] == 0.5