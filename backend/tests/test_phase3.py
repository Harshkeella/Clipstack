"""Phase 3 check: real ingestion, hybrid search, idempotency.

Indexes the actual vault. First run downloads the embedding models (~150MB).

Run:  python -m backend.tests.test_phase3
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.ingestion import pipeline  # noqa: E402
from backend.app.services.stores import registry  # noqa: E402
from backend.app.vector import index  # noqa: E402


def test_ingest() -> None:
    report = pipeline.ingest()
    print(f"  ingest: scanned={report.scanned} new={report.new} updated={report.updated} "
          f"unchanged={report.unchanged} skipped={report.skipped} failed={report.failed} "
          f"chunks={report.chunks_written} in {report.duration_seconds}s")
    for err in report.errors[:5]:
        print(f"    ERROR {err}")
    assert not report.errors, report.errors
    assert index.count() > 0, "nothing indexed"


def test_idempotent() -> None:
    """The point of the content hash: a second run must be a no-op."""
    before = index.count()
    report = pipeline.ingest()
    after = index.count()

    assert report.new == 0 and report.updated == 0, \
        f"re-run reprocessed documents: new={report.new} updated={report.updated}"
    assert report.chunks_written == 0, f"re-run wrote {report.chunks_written} chunks"
    assert before == after, f"point count moved {before} -> {after}"
    print(f"  idempotent ok   second run: 0 new, 0 updated, {after} points unchanged")


def test_hybrid_search() -> None:
    # BM25 terms are picked from what the vault actually contains. A rare
    # proper noun is exactly the case dense embeddings blur and BM25 nails.
    cases = [
        ("what makes retrieval quality the bottleneck for enterprise AI", "dense"),
        ("Karpathy", "bm25"),
        ("OpenRouter", "bm25"),
        ("chunking strategy", "dense"),
    ]
    for query, method in cases:
        fn = index.search_dense if method == "dense" else index.search_sparse
        hits = fn(query, limit=3)
        print(f"  [{method:5}] {query[:45]:45} -> {len(hits)} hits")
        for h in hits[:2]:
            print(f"           {h['score']:.3f}  {h['title'][:42]:42} | {h['heading'][:24]}")
        assert hits, f"no hits for {query!r} via {method}"


def test_dense_and_sparse_differ() -> None:
    """If both paths returned the same thing, one of them is not wired up."""
    query = "vector database"
    dense = {h["chunk_id"] for h in index.search_dense(query, limit=10)}
    sparse = {h["chunk_id"] for h in index.search_sparse(query, limit=10)}
    assert dense and sparse
    overlap = len(dense & sparse)
    print(f"  independence ok dense/sparse top-10 overlap = {overlap}/10")
    assert dense != sparse, "dense and sparse returned identical sets"


def test_stats() -> None:
    stats = registry().stats()
    print(f"  registry: {stats}  qdrant points: {index.count()}")
    assert stats["chunks"] == index.count(), \
        f"registry says {stats['chunks']} chunks, qdrant holds {index.count()}"


if __name__ == "__main__":
    print("phase 3")
    test_ingest()
    test_idempotent()
    test_hybrid_search()
    test_dense_and_sparse_differ()
    test_stats()
    print("PASS")
