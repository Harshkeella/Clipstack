"""Phase 1 check: config loads, stores reachable, registry is idempotent.

Run:  python -m backend.tests.test_phase1
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.config.settings import get_settings, tuned  # noqa: E402
from backend.app.services import stores  # noqa: E402
from backend.app.services.registry import Registry  # noqa: E402


def test_settings() -> None:
    s = get_settings()
    assert s.vault.is_dir(), f"vault missing: {s.vault}"
    assert tuned("retrieval.dense_top_k") == 30
    assert tuned("retrieval.plans.multi_hop.graph") == 0.60
    assert tuned("nope.missing", "fallback") == "fallback"
    print(f"  settings ok   vault={s.vault}  provider={s.llm_provider}")


def test_registry_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        reg = Registry(Path(tmp) / "t.db")
        meta = {"document_id": "d1", "path": "a.md", "title": "A",
                "content_hash": "h1", "word_count": 10, "tags": ["x"]}

        reg.upsert(meta, chunk_count=3)
        reg.mark_graph_extracted("d1")
        reg.upsert(meta, chunk_count=3)          # same hash -> nothing changes
        assert reg.stats() == {"documents": 1, "chunks": 3, "graph_documents": 1}
        assert reg.get("d1")["tags"] == ["x"]

        meta["content_hash"] = "h2"              # content changed
        reg.upsert(meta, chunk_count=5)
        rec = reg.get("d1")
        assert rec["chunk_count"] == 5
        assert rec["graph_extracted"] == 0, "changed content must invalidate extraction"

        reg.log_query("q", {"type": "semantic"})
        assert reg.recent_queries()[0]["trace"]["type"] == "semantic"
        reg.close()
    print("  registry ok   idempotent, invalidates on hash change")


def test_stores() -> None:
    h = stores.health()
    for name, state in h.items():
        print(f"  {name:9} {'ok' if state.get('ok') else 'FAIL'}  "
              f"{ {k: v for k, v in state.items() if k != 'ok'} }")
    assert h["qdrant"]["ok"], h["qdrant"]
    assert h["neo4j"]["ok"], h["neo4j"]


if __name__ == "__main__":
    print("phase 1")
    test_settings()
    test_registry_idempotent()
    stores.init_neo4j()
    test_stores()
    print("PASS")
