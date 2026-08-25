"""Diagram boxes must not survive into the extraction prompt.

An architecture article is ~40% fenced ASCII diagrams, and their box labels
("API Gateway", "Shard Router", "Object Store") read to an LLM as proper nouns.
It then emits one node per box and no edges, because the arrows joining them are
art rather than sentences. Stripping is what keeps the graph made of things the
prose actually names.

No API calls. Run:  python -m backend.tests.test_prose_only
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.extraction.extractor import prose_only  # noqa: E402

DIAGRAM = """
Documents land in a queue before the workers embed them.

```
POST /documents
       │
       ▼
  API Gateway ──> Shard Router ──> Object Store
       │
       ▼
   Chunker ──> Embedding Queue
```

We store vectors in Qdrant and metadata in PostgreSQL.
"""

LOOSE_ART = """
Kafka feeds the indexer.

Document updated
   │
   ▼
new document version
   │
   ▼
mark previous version inactive

Elastic handles BM25 while Qdrant handles semantics.
"""


def test_fenced_diagram_is_stripped() -> None:
    out = prose_only(DIAGRAM)
    for box in ("API Gateway", "Shard Router", "Object Store", "Chunker", "Embedding Queue"):
        assert box not in out, f"diagram box {box!r} survived into the prompt"
    # The sentences on either side must survive, or stripping has eaten the signal.
    assert "Qdrant" in out and "PostgreSQL" in out
    assert "queue before the workers embed them" in out
    print("  fenced diagram stripped, surrounding prose kept")


def test_loose_box_art_is_stripped() -> None:
    out = prose_only(LOOSE_ART)
    assert "│" not in out and "▼" not in out, "box-drawing characters survived"
    assert "Kafka feeds the indexer." in out
    assert "Elastic handles BM25 while Qdrant handles semantics." in out
    print("  loose art stripped, prose kept")


def test_markdown_is_not_mistaken_for_art() -> None:
    # Lists, blockquotes and tables are prose and routinely carry the facts.
    # A stripper tuned on `-` or `|` would silently eat all three.
    text = (
        "Qdrant stores the vectors.\n"
        "- Kafka queues the documents\n"
        "- Redis caches the results\n"
        "> Elastic handles BM25.\n"
        "| Store | Role |\n"
    )
    out = prose_only(text)
    for line in ("- Kafka queues the documents", "- Redis caches the results",
                 "> Elastic handles BM25.", "| Store | Role |"):
        assert line in out, f"markdown line was stripped as art: {line!r}"
    print("  markdown lists, quotes and tables survive")


def test_plain_prose_is_untouched() -> None:
    text = "Anthropic developed Claude. Claude is served through Amazon Bedrock."
    assert prose_only(text) == text, "stripping damaged ordinary prose"
    print("  plain prose passes through unchanged")


def test_inline_code_survives() -> None:
    # Single backticks are not fences; a sentence about `document_id` is prose.
    text = "The `document_id` field keys every chunk in Qdrant."
    assert prose_only(text) == text
    print("  inline code left alone")


if __name__ == "__main__":
    for check in (test_fenced_diagram_is_stripped,
                  test_loose_box_art_is_stripped,
                  test_markdown_is_not_mistaken_for_art,
                  test_plain_prose_is_untouched,
                  test_inline_code_survives):
        check()
    print("ok")
