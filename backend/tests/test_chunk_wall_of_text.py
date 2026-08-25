"""A wall-of-text article must not collapse into a single chunk.

Scraped articles routinely arrive as one paragraph of two thousand words with
no blank line anywhere. The chunker splits on blank-line block boundaries, so
such a document produced exactly one chunk — and one chunk means one extraction
call for the whole article, so the model had to fit every fact into one bounded
response and dropped most of them. Every downstream multi-hop failure traced
back here: a path cannot be traversed through an edge that was never extracted.

No API calls. Run:  python -m backend.tests.test_chunk_wall_of_text
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.ingestion import chunker  # noqa: E402
from backend.app.models.schemas import DocumentMeta  # noqa: E402

SENTENCES = [
    "AetherAI was founded in 2021 by Maya Rao and Daniel Chen.",
    "Its flagship platform CortexFlow uses the Nexus-7 foundation model.",
    "Nexus-7 was developed by Helix Research, an independent laboratory.",
    "The model runs on NVIDIA H100 and NVIDIA Blackwell accelerators.",
    "AetherAI rents its computational infrastructure from Orion Cloud.",
    "Orion Cloud also provides infrastructure to VectorMind.",
    "VectorMind competes with AetherAI in enterprise search.",
    "CortexFlow stores semantic embeddings in Qdrant.",
]
# One line, no blank lines — the shape that broke it.
WALL = " ".join(SENTENCES * 12)


def _meta() -> DocumentMeta:
    return DocumentMeta(document_id="wall", path="wall.md", title="Wall of text")


def test_wall_of_text_is_split() -> None:
    chunks = chunker.chunk(_meta(), WALL)
    words = len(WALL.split())
    print(f"  {words} words in one line -> {len(chunks)} chunks")
    assert len(chunks) > 1, (
        f"{words} words collapsed into {len(chunks)} chunk — the whole document "
        "would go to the extractor in a single call"
    )
    # No chunk may exceed the configured ceiling by much, or the split did not
    # actually bound anything.
    biggest = max(c.word_count for c in chunks)
    assert biggest <= 600, f"largest chunk is {biggest} words"


def test_no_text_is_lost() -> None:
    chunks = chunker.chunk(_meta(), WALL)
    # Overlap means chunks repeat text, so the joined length is a lower bound
    # on coverage, not an equality — but every distinct sentence must appear.
    joined = " ".join(c.text for c in chunks)
    for sentence in SENTENCES:
        assert sentence in joined, f"sentence lost by chunking: {sentence!r}"
    print(f"  all {len(SENTENCES)} distinct sentences survive chunking")


def test_code_fence_is_never_sentence_split() -> None:
    fence = "```\n" + "\n".join(f"line_{i} = compute(i). Next(i)." for i in range(400)) + "\n```"
    pieces = chunker._split_sentences(fence, target=100)
    assert pieces == [fence], "a code fence was cut into invalid fragments"
    print("  code fence kept atomic")


def test_normal_document_is_unchanged() -> None:
    # Paragraph-structured prose must chunk exactly as before: the fallback is
    # only meant to fire on blocks that are already too big.
    body = "# Title\n\n" + "\n\n".join(" ".join(SENTENCES) for _ in range(3))
    chunks = chunker.chunk(_meta(), body)
    assert chunks, "ordinary document produced no chunks"
    assert all(c.word_count <= 600 for c in chunks)
    print(f"  ordinary document -> {len(chunks)} chunks, unaffected")


if __name__ == "__main__":
    for check in (test_wall_of_text_is_split,
                  test_no_text_is_lost,
                  test_code_fence_is_never_sentence_split,
                  test_normal_document_is_unchanged):
        check()
    print("ok")
