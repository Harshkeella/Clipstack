"""Phase 2 check: frontmatter, hashing, graph filter, structure-aware chunking.

Run:  python -m backend.tests.test_phase2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.config.settings import get_settings  # noqa: E402
from backend.app.ingestion import chunker, vault  # noqa: E402
from backend.app.models.schemas import DocumentMeta  # noqa: E402

DOC = """---
title: "Test Article"
source: https://medium.com/x/y
author: "A Person"
tags: ["article", "medium"]
category: "Work"
subcategory: "AI"
---

Intro paragraph about retrieval.

# Training Infrastructure

They used 8000 GPUs.

Second paragraph here.

```python
# this hash is not a heading
def f():
    return 1
```

## Costs

![](assets/pic.png)

Roughly two million dollars.
"""


def test_parse_and_hash() -> None:
    front, body = vault.parse(DOC)
    assert front["title"] == "Test Article"
    assert front["subcategory"] == "AI"
    assert body.lstrip().startswith("Intro paragraph")

    # Frontmatter is excluded from the hash: a re-clip bumps `clipped:` and
    # must not read as changed content.
    reclipped = DOC.replace('author: "A Person"', 'author: "A Person"\nclipped: 2026-01-01')
    assert vault.content_hash(body) == vault.content_hash(vault.parse(reclipped)[1])
    assert vault.content_hash(body) != vault.content_hash(body + "\n\nnew text")
    print("  parse+hash ok   frontmatter excluded from content hash")


def test_graph_filter() -> None:
    ai = DocumentMeta(document_id="1", path="a.md", title="A", subcategory="AI",
                      content_hash="h")
    cricket = DocumentMeta(document_id="2", path="b.md", title="Sri Lanka 84-4 in 33.2 Overs",
                           subcategory="Sports", tags=["clipped"], content_hash="h")
    ukraine = DocumentMeta(document_id="3", path="c.md", title="Ukraine grain deal",
                           subcategory="News", tags=["clipped"], content_hash="h")

    assert vault.wants_graph(ai)
    assert not vault.wants_graph(cricket)
    # word-boundary check: "AI" must not match inside "Ukraine"
    assert not vault.wants_graph(ukraine)
    print("  graph filter ok  AI kept, cricket/news skipped")


def test_chunking() -> None:
    front, body = vault.parse(DOC)
    meta = DocumentMeta(document_id="doc1", path="a.md", title="Test Article",
                        url="https://medium.com/x/y", content_hash="h")
    chunks = chunker.chunk(meta, body)

    assert chunks, "produced no chunks"
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert all(c.chunk_id == f"doc1::{c.position:04d}" for c in chunks)
    assert all(c.title == "Test Article" and c.source_url for c in chunks)

    joined = "\n".join(c.text for c in chunks)
    assert "assets/pic.png" not in joined, "image-only line should be dropped"
    assert "def f():" in joined, "code fence content lost"

    # The `#` inside the fence must not have opened a section.
    headings = {c.heading for c in chunks}
    assert "this hash is not a heading" not in headings, headings
    assert "Training Infrastructure" in headings, headings

    costs = [c for c in chunks if c.heading == "Costs"]
    assert costs and costs[0].heading_path == ["Training Infrastructure", "Costs"], \
        [c.heading_path for c in chunks]
    print(f"  chunking ok     {len(chunks)} chunks, headings={sorted(headings)}")


def test_real_vault() -> None:
    v = get_settings().vault
    files = list(vault.scan(v))
    assert files, "no markdown found in vault"

    total = graphed = 0
    for path in files:
        meta, body = vault.read(v, path)
        if meta.word_count < 120:
            continue
        cs = chunker.chunk(meta, body)
        total += len(cs)
        graphed += vault.wants_graph(meta)
        assert all(c.word_count > 0 for c in cs), meta.path

    print(f"  real vault ok   {len(files)} files -> {total} chunks, "
          f"{graphed} qualify for graph extraction")


if __name__ == "__main__":
    print("phase 2")
    test_parse_and_hash()
    test_graph_filter()
    test_chunking()
    test_real_vault()
    print("PASS")
