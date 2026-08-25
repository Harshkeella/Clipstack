"""Phase 5 check: routing, fusion, entity linking, reranking, full pipeline.

Runs against the real indexed vault. First run downloads the reranker (~1GB).

Run:  python -m backend.tests.test_phase5
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.reranking import reranker  # noqa: E402
from backend.app.retrieval import fusion, graph_retrieval, pipeline, query  # noqa: E402

QUERIES = [
    "what makes retrieval quality the bottleneck for enterprise AI",
    "OpenRouter",
    "what should an AI engineer learn in 2026",
    "how does memory work in AI systems",
]


def test_router() -> None:
    query.demo()
    fusion.demo()
    print("  router+fusion ok  (self-checks pass)")


def test_entity_linking() -> None:
    """Linking must use the same normalisation entity resolution used."""
    linked = graph_retrieval.link_entities("what did OpenAI build with GPT-4")
    print(f"  entity linking   {len(linked)} linked: "
          f"{[e['name'] for e in linked][:5]}")
    # An empty graph is a valid state here; the call must still not blow up.
    assert isinstance(linked, list)


def test_reranker() -> None:
    if not reranker.available():
        print("  SKIP reranker — model unavailable")
        return
    candidates = [
        {"chunk_id": "1", "text": "The capital of France is Paris."},
        {"chunk_id": "2", "text": "BM25 handles exact technical terms that dense "
                                  "embeddings blur, like model and package names."},
        {"chunk_id": "3", "text": "Cricket scores from the third test match."},
    ]
    ranked = reranker.rerank("why use BM25 for technical terms", candidates, top_k=3)
    assert ranked[0]["chunk_id"] == "2", [r["chunk_id"] for r in ranked]
    # The two irrelevant chunks both score ~0, so their order relative to each
    # other is arbitrary. What matters is the gap to the relevant one.
    assert ranked[0]["rerank_score"] - ranked[1]["rerank_score"] > 0.5, \
        [(r["chunk_id"], r["rerank_score"]) for r in ranked]
    print(f"  reranker ok      relevant chunk promoted "
          f"({ranked[0]['rerank_score']:.3f} vs {ranked[1]['rerank_score']:.3f})")


def test_pipeline() -> None:
    for text in QUERIES:
        result = pipeline.retrieve(text, top_k=5)
        trace = result["trace"]
        plan = trace["plan"]

        print(f"\n  query: {text[:58]}")
        print(f"    type={plan['query_type']} "
              f"w(d/b/g)={plan['dense_weight']}/{plan['bm25_weight']}/{plan['graph_weight']} "
              f"signals={plan['signals']}")
        print(f"    candidates={trace['candidates']} fused={trace['fused']} "
              f"-> evidence={trace['reranked']} in {trace['total_seconds']}s")

        for item in result["evidence"][:2]:
            sources = "+".join(item["retrieval_sources"])
            score = item.get("rerank_score")
            print(f"      [{sources:16}] {'' if score is None else f'{score:6.2f} '}"
                  f"{item['title'][:40]:40} | {item['heading'][:22]}")

        assert result["evidence"] or result["graph_facts"], f"no evidence for {text!r}"
        for item in result["evidence"]:
            assert item["retrieval_sources"], "evidence lost its provenance"
            assert item.get("chunk_id") and item.get("document_id")


def test_lexical_beats_dense_on_rare_term() -> None:
    """The whole reason BM25 is in the pipeline."""
    result = pipeline.retrieve("OpenRouter", top_k=5)
    assert result["plan"].query_type == "lexical", result["plan"].query_type
    sources = {s for e in result["evidence"] for s in e["retrieval_sources"]}
    assert "bm25" in sources, sources
    titles = [e["title"] for e in result["evidence"]]
    assert any("OpenRouter" in t for t in titles), titles
    print(f"\n  lexical route ok  BM25 contributed; top title: {titles[0][:50]!r}")


if __name__ == "__main__":
    print("phase 5")
    test_router()
    test_entity_linking()
    test_reranker()
    test_pipeline()
    test_lexical_beats_dense_on_rare_term()
    print("\nPASS")
