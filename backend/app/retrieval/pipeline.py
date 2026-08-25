"""
The hybrid retrieval pipeline.

    query -> link entities -> plan -> [dense | bm25 | graph] -> RRF
          -> dedupe -> rerank -> optional graph expansion -> context

Entity linking runs *before* routing, because whether the query names a known
entity is one of the strongest signals for which route to take.

The three retrievers run concurrently — they hit different systems and none
depends on another's output, so the wall-clock cost is the slowest one rather
than the sum.

Everything the pipeline decided is recorded in a trace and returned alongside
the results. That trace is the difference between "the answer was wrong" and
"the answer was wrong because BM25 out-ranked the right chunk at fusion".
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..config.settings import tuned
from ..reranking import reranker
from ..vector import index as vector_index
from . import fusion, graph_retrieval
from .query import RetrievalPlan, plan as build_plan

log = logging.getLogger("siglum.retrieval")


def retrieve(query: str, top_k: int | None = None) -> dict[str, Any]:
    """Run the full pipeline. Returns evidence plus a debug trace."""
    started = time.monotonic()
    timings: dict[str, float] = {}

    # 1. entity linking -------------------------------------------------
    mark = time.monotonic()
    linked = graph_retrieval.link_entities(query)
    timings["link"] = round(time.monotonic() - mark, 3)

    # 2. plan -----------------------------------------------------------
    plan = build_plan(query, [e["name"] for e in linked])
    entity_ids = [e["id"] for e in linked]

    # 3. parallel retrieval ---------------------------------------------
    mark = time.monotonic()
    dense_k = tuned("retrieval.dense_top_k", 30)
    bm25_k = tuned("retrieval.bm25_top_k", 30)

    def run_dense() -> list[dict[str, Any]]:
        if plan.dense_weight <= 0:
            return []
        return vector_index.search_dense(plan.normalized, limit=dense_k)

    def run_bm25() -> list[dict[str, Any]]:
        if plan.bm25_weight <= 0:
            return []
        return vector_index.search_sparse(plan.normalized, limit=bm25_k)

    def run_graph() -> list[dict[str, Any]]:
        if plan.graph_weight <= 0 or not entity_ids:
            return []
        return graph_retrieval.traverse(entity_ids, plan)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {"dense": pool.submit(run_dense),
                   "bm25": pool.submit(run_bm25),
                   "graph": pool.submit(run_graph)}
        results: dict[str, list[dict[str, Any]]] = {}
        for name, future in futures.items():
            try:
                results[name] = future.result()
            except Exception as exc:
                log.error("%s retrieval failed: %s", name, exc)
                results[name] = []
    timings["retrieve"] = round(time.monotonic() - mark, 3)

    # 4. fusion ----------------------------------------------------------
    mark = time.monotonic()
    fused = fusion.fuse(
        results,
        weights={"dense": plan.dense_weight, "bm25": plan.bm25_weight,
                 "graph": plan.graph_weight},
        limit=tuned("retrieval.rerank_input", 40),
    )
    candidates = fusion.dedupe(fused)
    timings["fuse"] = round(time.monotonic() - mark, 3)

    # 5. rerank ----------------------------------------------------------
    mark = time.monotonic()
    top_k = top_k or tuned("retrieval.final_evidence", 10)
    evidence = reranker.rerank(plan.normalized, candidates, top_k=top_k)
    timings["rerank"] = round(time.monotonic() - mark, 3)

    # 6. graph expansion --------------------------------------------------
    # Only when the plan asked for it, and only around entities that actually
    # linked. Expanding every retrieved chunk's entities is how a 10-item
    # context turns into a 200-item one.
    expansion: list[dict[str, Any]] = []
    if plan.requires_graph_expansion and linked:
        mark = time.monotonic()
        known = {e["chunk_id"] for e in evidence}
        expansion = [f for f in graph_retrieval.expand(
            [e["name"] for e in linked], hops=max(1, plan.max_hops))
            if f["chunk_id"] not in known]
        timings["expand"] = round(time.monotonic() - mark, 3)

    graph_facts = [e for e in evidence if e.get("kind") == "graph_fact"] + expansion
    text_evidence = [e for e in evidence if e.get("kind") != "graph_fact"]

    trace = {
        "plan": plan.to_dict(),
        "linked_entities": [{"id": e["id"], "name": e["name"],
                             "type": e["entity_type"]} for e in linked],
        "candidates": {name: len(items) for name, items in results.items()},
        "fused": len(fused),
        "after_dedupe": len(candidates),
        "reranked": len(evidence),
        "reranker_used": any(e.get("reranked") for e in evidence),
        "expanded": len(expansion),
        "timings": timings,
        "total_seconds": round(time.monotonic() - started, 3),
    }
    log.info("retrieved %r type=%s candidates=%s -> %d evidence in %.2fs",
             query[:60], plan.query_type, trace["candidates"],
             len(evidence), trace["total_seconds"])

    return {
        "query": query,
        "plan": plan,
        "evidence": text_evidence,
        "graph_facts": graph_facts,
        "all_evidence": evidence,
        "trace": trace,
    }
