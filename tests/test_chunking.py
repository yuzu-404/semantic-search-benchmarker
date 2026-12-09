from src.chunking import FixedSizeChunker, StructureAwareChunker


def test_chunk_overlap():
    text = " alpha beta gamma delta epsilon zeta eta theta iota kappa"
    chunker = FixedSizeChunker(5, 2)
    chunks = chunker.split(text, "test.md")

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        previous_tokens = chunker.encoding.encode(previous.content)
        current_tokens = chunker.encoding.encode(current.content)

        assert previous_tokens[-2:] == current_tokens[:2]


def test_code_fence_preservation():
    code_block = "```python\n# Code comment\nprint('hello')\n```"
    text = f"# Introduction\n{code_block}\n# Next Section\nMore text."

    chunks = StructureAwareChunker().split(text, "test.md")

    assert len(chunks) == 2
    assert code_block in chunks[0].content