"""
Query understanding and routing.

Decides what kind of question this is and therefore which retrieval paths to
spend effort on. "Which article mentioned HNSW?" wants BM25; "who developed the
model that powers ChatGPT?" wants two graph hops; "what are the advantages of
GraphRAG?" wants dense.

Deliberately deterministic. An LLM router would add a round-trip of latency and
a source of nondeterminism to every single query, in exchange for classifying
a handful of grammatical patterns that regexes already catch. The LLM is kept
as a tie-breaker for genuinely ambiguous queries only, and even then the
deterministic signals stay in the trace so a bad route is debuggable.

The output is a RetrievalPlan, which is logged verbatim — when an answer is
wrong, the first question is always "what did it decide to search?".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..config.settings import tuned
from ..ontology import schema

log = logging.getLogger("siglum.query")

QUERY_TYPES = ("semantic", "lexical", "entity_lookup", "relationship",
               "multi_hop", "complex")

# Surface forms that map onto ontology relationships. Hand-written because the
# relationship names themselves ("TRAINED_ON") never appear in real questions.
RELATION_CUES: dict[str, tuple[str, ...]] = {
    "DEVELOPED": ("developed", "built", "created", "made", "behind"),
    "RELEASED": ("released", "launched", "shipped", "announced"),
    "POWERS": ("powers", "powered by", "runs on", "drives", "underpins"),
    "USES": ("uses", "using", "used by", "relies on", "adopted"),
    "FOUNDED": ("founded", "co-founded", "started"),
    "WORKS_FOR": ("works for", "works at", "employed"),
    "ACQUIRED": ("acquired", "bought", "acquisition"),
    "INVESTED_IN": ("invested", "investment", "funding", "backed"),
    "PARTNERED_WITH": ("partnered", "partnership", "collaborated"),
    "TRAINED_ON": ("trained on", "training data"),
    "TRAINED_USING": ("trained using", "trained with"),
    "EVALUATED_ON": ("evaluated on", "benchmarked", "scores on"),
    "BASED_ON": ("based on", "derived from", "built on top of"),
    "FINETUNED_FROM": ("finetuned", "fine-tuned"),
    "COMPETES_WITH": ("competes", "competitor", "rival", "versus", "vs"),
    "INTEGRATES_WITH": ("integrates", "integration", "works with"),
    "HEADQUARTERED_IN": ("headquartered", "based in", "hq"),
    "AUTHORED": ("authored", "wrote", "paper by"),
    "IMPLEMENTS": ("implements", "implementation of"),
    "HOSTED_ON": ("hosted on", "hosted by"),
    "REPLACES": ("replaces", "replaced"),
}

# Multi-hop reads as a relative clause chaining two relations:
# "the model THAT POWERS ...", "the company BEHIND the model ...".
MULTI_HOP = re.compile(
    r"\b(that|which|who)\s+(\w+s|developed|powers|uses|built|created|owns|made)\b"
    r"|\bbehind the\b|\bmakers? of\b|\bcreators? of\b",
    re.IGNORECASE,
)
# The relative-clause pattern above only catches one phrasing. Real chained
# questions just as often stack prepositions instead — "connected to Maya Rao
# THROUGH her company, its platform and the model POWERING it" — which has no
# "that/which" anywhere. Each marker is a weak hint; two or more of them in one
# question is a chain, and "indirect" says so outright.
CHAIN_MARKER = re.compile(
    r"\b(?:through|via|behind|powering|underlying|supporting|"
    r"used by|relied on by|associated with|connected to|linked to|"
    r"responsible for|based on|belongs? to|owned by|operated by)\b",
    re.IGNORECASE,
)
INDIRECT = re.compile(r"\b(?:indirect(?:ly)?|ultimately|eventually|chain of|several steps)\b",
                      re.IGNORECASE)

COMPARISON = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference between|differences|"
    r"how do .* differ|across|various|different (companies|models|approaches|tools))\b",
    re.IGNORECASE,
)
# Signals a lexical match will beat a semantic one: quoted strings, PascalCase
# product names, ALLCAPS acronyms, versions, package-ish tokens.
#
# Every alternation is non-capturing. With a capturing group anywhere in the
# pattern, re.findall returns the group instead of the whole match, so an
# acronym hit came back as '' — which is truthy in a list and silently routed
# conceptual questions down the lexical path.
LEXICAL = re.compile(
    r'"[^"]+"'                       # "exact phrase"
    r"|\b[A-Z]{2,}\b"                # HNSW, RAG, GPU
    r"|\b[A-Z][a-z]+[A-Z]\w*\b"      # OpenRouter, ChatGPT, PyTorch
    r"|\b\w+[-_]\w+\b"               # bge-small, snake_case
    r"|\bv?\d+\.\d+\b"               # 3.11, v1.5
    r"|\b\w+\.(?:py|js|ts|json|yaml)\b"
)

# Wording that asks for an explanation rather than a lookup. A conceptual
# question stays semantic even when it happens to contain an acronym —
# "how does memory work in AI systems" is not a search for the token "AI".
CONCEPTUAL = re.compile(
    r"\b(how|why|explain|describe|advantages?|disadvantages?|benefits?|"
    r"trade-?offs?|should|learn|work|works|mean|means|matter|"
    r"what (are|is) (the|a|an))\b",
    re.IGNORECASE,
)
ENTITY_LOOKUP = re.compile(
    r"^\s*(what|which|list|show|tell me)\b.*\b(does|do|is|are|has|have|about)\b",
    re.IGNORECASE,
)
STOPWORDS = frozenset("""
a an the and or but of in on at to for with from by as is are was were be been
what which who whom whose when where why how do does did can could should would
tell show list give me my i it its this that these those about into over under
""".split())


@dataclass
class RetrievalPlan:
    """What the router decided, and why. Logged with every query."""

    query: str
    normalized: str
    query_type: str
    dense_weight: float
    bm25_weight: float
    graph_weight: float
    requires_graph_expansion: bool
    max_hops: int
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "dense_weight": self.dense_weight,
            "bm25_weight": self.bm25_weight,
            "graph_weight": self.graph_weight,
            "requires_graph_expansion": self.requires_graph_expansion,
            "max_hops": self.max_hops,
            "keywords": self.keywords,
            "entities": self.entities,
            "relations": self.relations,
            "signals": self.signals,
            "confidence": round(self.confidence, 2),
        }


def normalize(query: str) -> str:
    return re.sub(r"\s+", " ", (query or "").strip())


def keywords(query: str) -> list[str]:
    """Content words, for BM25 and for entity candidate generation."""
    tokens = re.findall(r"[A-Za-z0-9][\w.\-]*", query)
    return [t for t in tokens if t.lower() not in STOPWORDS and len(t) > 1]


def detect_relations(query: str) -> list[str]:
    """Ontology relationships this query's wording implies."""
    lowered = f" {query.lower()} "
    found = []
    for relation, cues in RELATION_CUES.items():
        if any(f" {cue} " in lowered or lowered.strip().startswith(cue) for cue in cues):
            found.append(relation)
    return found


def classify(query: str, linked_entities: list[str] | None = None) -> tuple[str, list[str], float]:
    """Pick a query type from deterministic signals.

    Returns (type, signals-that-fired, confidence). Low confidence is the hook
    an LLM tie-breaker would use; the pipeline currently just proceeds, since
    every plan searches all three paths and only the weighting changes.
    """
    signals: list[str] = []
    entities = linked_entities or []
    relations = detect_relations(query)
    lexical_hits = LEXICAL.findall(query)

    if relations:
        signals.append(f"relation-cue:{','.join(relations[:3])}")
    if entities:
        signals.append(f"linked-entity:{','.join(entities[:3])}")
    if lexical_hits:
        signals.append(f"lexical-token:{lexical_hits[0]!r}")

    if COMPARISON.search(query):
        signals.append("comparison")
        return "complex", signals, 0.9

    if MULTI_HOP.search(query) and (relations or entities):
        signals.append("relative-clause")
        return "multi_hop", signals, 0.85

    # "indirectly connected", or two chained prepositions, is a multi-hop
    # question written without a relative clause. It still needs an entity:
    # without a start node there is nothing to traverse from, and routing it
    # deep would only widen a search that has no anchor.
    chain_hits = CHAIN_MARKER.findall(query)
    if entities and (INDIRECT.search(query) or len(chain_hits) >= 2):
        signals.append(f"chain:{len(chain_hits)}"
                       + (",indirect" if INDIRECT.search(query) else ""))
        return "multi_hop", signals, 0.8

    # Two distinct relation cues in one question is a chain even without the
    # grammatical marker: "who founded the company that acquired X".
    if len(relations) >= 2:
        signals.append("two-relations")
        return "multi_hop", signals, 0.75

    if relations and entities:
        return "relationship", signals, 0.85
    if relations:
        return "relationship", signals, 0.6

    if entities and ENTITY_LOOKUP.match(query):
        return "entity_lookup", signals, 0.8
    if entities:
        return "entity_lookup", signals, 0.65

    # A short query that is mostly a rare literal token is a lookup, not a
    # concept question — but only when it is not phrased as an explanation
    # request. "how does memory work in AI systems" contains an acronym and
    # is still a semantic question.
    if lexical_hits and not CONCEPTUAL.search(query) and len(keywords(query)) <= 5:
        signals.append("short-literal")
        return "lexical", signals, 0.8

    signals.append("default-semantic")
    return "semantic", signals, 0.5


def plan(query: str, linked_entities: list[str] | None = None) -> RetrievalPlan:
    """Build the retrieval plan for a query."""
    normalized = normalize(query)
    query_type, signals, confidence = classify(normalized, linked_entities)
    weights = tuned(f"retrieval.plans.{query_type}", {}) or {}

    return RetrievalPlan(
        query=query,
        normalized=normalized,
        query_type=query_type,
        dense_weight=float(weights.get("dense", 0.5)),
        bm25_weight=float(weights.get("bm25", 0.3)),
        graph_weight=float(weights.get("graph", 0.2)),
        requires_graph_expansion=bool(weights.get("expand", False)),
        max_hops=int(weights.get("hops", 0)),
        keywords=keywords(normalized),
        entities=linked_entities or [],
        relations=detect_relations(normalized),
        signals=signals,
        confidence=confidence,
    )


def demo() -> None:
    """Self-check: the six categories the spec names must route correctly."""
    cases = [
        ("What are the advantages of GraphRAG?", "semantic", []),
        ("Which article mentioned HNSW?", "lexical", []),
        ("OpenRouter", "lexical", []),
        ("What technologies does OpenAI use?", "entity_lookup", ["OpenAI"]),
        ("Which model powers ChatGPT?", "relationship", ["ChatGPT"]),
        ("Who developed the model that powers ChatGPT?", "multi_hop", ["ChatGPT"]),
        # Chained prepositions, no relative clause. This phrasing routed to
        # entity_lookup and therefore traversed exactly one hop, which is why
        # long questions failed even when every edge existed.
        ("Which GPU manufacturer is connected to Maya Rao through her company, "
         "its platform and the model powering it?", "multi_hop", ["Maya Rao"]),
        ("Which organization indirectly connects Maya Rao to Aurora-Embed?",
         "multi_hop", ["Maya Rao"]),
        ("Compare how different companies are using vector databases for RAG.",
         "complex", []),
        # Conceptual questions that happen to contain an acronym must not be
        # dragged onto the lexical path by it.
        ("how does memory work in AI systems", "semantic", []),
        ("what should an AI engineer learn in 2026", "semantic", []),
    ]
    for query, expected, entities in cases:
        result = plan(query, entities)
        assert result.query_type == expected, \
            f"{query!r} -> {result.query_type}, expected {expected} ({result.signals})"

    # findall must yield whole matches, never empty capture groups.
    assert all(LEXICAL.findall(q) for q in ("HNSW", "OpenRouter", "bge-small", "v1.5"))
    assert "" not in LEXICAL.findall("Which article mentioned HNSW in v1.5?")

    # Weights come from tuning.yaml and must actually differ by type.
    assert plan("Which model powers ChatGPT?", ["ChatGPT"]).graph_weight > \
           plan("What are the advantages of GraphRAG?").graph_weight
    assert plan("Which article mentioned HNSW?").bm25_weight > 0.5

    hop = plan("Who developed the model that powers ChatGPT?", ["ChatGPT"])
    assert hop.requires_graph_expansion
    # A chain question must ask for real depth. One hop cannot answer a
    # question whose answer sits four relations away, however good the graph is.
    deep = plan("Which GPU manufacturer is connected to Maya Rao through her "
                "company, its platform and the model powering it?", ["Maya Rao"])
    assert deep.max_hops >= 4, f"chain question planned only {deep.max_hops} hops"

    # A chain marker with no linked entity has no start node, so it must not be
    # routed deep — a rudderless deep walk is worse than a shallow one.
    assert plan("what is powering modern search?", []).query_type != "multi_hop"

    assert "DEVELOPED" in detect_relations("who developed GPT-4")
    assert "ACQUIRED" in detect_relations("which company acquired Figma")
    assert detect_relations("what is a transformer") == []

    print("query router ok")


if __name__ == "__main__":
    demo()
