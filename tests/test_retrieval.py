from dotenv import load_dotenv

from src.chunking import DocumentChunk
from src.indexer import BM25Index, DenseIndex, OpenAIEmbedder, tokenize

load_dotenv()


def test_exact_keyword_retrieval():
    chunks = [
        DocumentChunk(
            chunk_id="1",
            content="Enable CUSTOM_CONFIG_FLAG_XYZ to activate caching.",
            parent_doc="config.md"
        ),
        DocumentChunk(
            chunk_id="2",
            content="Restart the application after configuration.",
            parent_doc="setup.md"
        ),
        DocumentChunk(
            chunk_id="3",
            content="Monitor application performance.",
            parent_doc="monitoring.md"
        )
    ]

    index = BM25Index(chunks)
    results = index.search("CUSTOM_CONFIG_FLAG_XYZ", 1)

    assert results[0].chunk.chunk_id == "1"


def test_semantic_retrieval():
    chunks = [
        DocumentChunk(
            chunk_id="1",
            content="git clone downloads a repository and its history.",
            parent_doc="clone.md"
        ),
        DocumentChunk(
            chunk_id="2",
            content="git status reports staged and unstaged changes.",
            parent_doc="status.md"
        ),
        DocumentChunk(
            chunk_id="3",
            content="git commit records staged modifications.",
            parent_doc="commit.md"
        ),
        DocumentChunk(
            chunk_id="4",
            content="git branch lists local branches.",
            parent_doc="branch.md"
        )
    ]

    query = "How can I copy an existing project onto my computer?"

    assert not set(tokenize(query)) & set(tokenize(chunks[0].content))

    index = DenseIndex(chunks, OpenAIEmbedder())
    results = index.search(query, 2)

    assert any(r.chunk.chunk_id == "1" for r in results)