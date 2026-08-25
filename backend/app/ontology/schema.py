"""
The AI & Technology ontology.

This is the controlled schema. Its job is to be the thing the LLM's output is
checked *against* — extraction proposes, the ontology disposes. Every node
label and relationship type the graph can ever contain is named here, and
every relationship declares which types may sit on each end of it.

That domain/range table is what stops a plausible-sounding hallucination
("Python TRAINED_ON San Francisco") from reaching Neo4j, and it is the same
table the UI's Ontology Explorer renders.
"""

from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------

PEOPLE = ("Person",)
ORGS = ("Organization",)
TECH = (
    "AI_Model", "AI_Product", "Software", "Framework", "Library",
    "Database", "Algorithm", "Method", "API", "Protocol",
)
INFRA = ("Hardware", "Cloud_Service")
DATA = ("Dataset", "Benchmark")
RESEARCH = ("Research_Paper",)
PLACES = ("Location", "Industry")

# Provenance nodes. The pipeline creates these from vault metadata; the LLM is
# never allowed to emit them, which is why they are listed separately.
PROVENANCE = ("Document", "Source_Chunk")

ENTITY_TYPES: tuple[str, ...] = PEOPLE + ORGS + TECH + INFRA + DATA + RESEARCH + PLACES
NODE_TYPES: tuple[str, ...] = ENTITY_TYPES + PROVENANCE

ACTORS = PEOPLE + ORGS
ARTIFACTS = TECH + INFRA
ANY_TECH = TECH + INFRA + DATA + RESEARCH


# ---------------------------------------------------------------------------
# Relationships: type -> (allowed source types, allowed target types)
# ---------------------------------------------------------------------------

RELATIONSHIPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # people and companies
    "FOUNDED":        (PEOPLE + ORGS, ORGS),
    "WORKS_FOR":      (PEOPLE, ORGS),
    "LEADS":          (PEOPLE, ORGS + ("Method",)),
    "INVESTED_IN":    (ACTORS, ORGS),
    "ACQUIRED":       (ORGS, ORGS + TECH),
    "OWNS":           (ACTORS, ORGS + ARTIFACTS),
    "PARTNERED_WITH": (ORGS, ORGS),

    # building and shipping
    "DEVELOPED":      (ACTORS, ANY_TECH),
    "RELEASED":       (ACTORS, ANY_TECH),
    "OPERATES":       (ORGS, INFRA + ("AI_Product", "Cloud_Service")),
    "PROVIDES":       (ORGS, ARTIFACTS + DATA),
    "POWERS":         (ARTIFACTS, ARTIFACTS),
    "USES":           (ACTORS + ARTIFACTS, ARTIFACTS + DATA),
    "BUILT_WITH":     (ARTIFACTS, ARTIFACTS),
    "HOSTED_ON":      (ARTIFACTS, INFRA),
    "DEPLOYED_ON":    (ARTIFACTS, INFRA),

    # training and evaluation
    "TRAINED_ON":     (("AI_Model",), DATA),
    "TRAINED_USING":  (("AI_Model",), INFRA + ("Framework", "Method", "Algorithm", "Software")),
    "EVALUATED_ON":   (("AI_Model", "Method", "Algorithm", "AI_Product"), DATA),

    # lineage
    "BASED_ON":       (ANY_TECH, ANY_TECH),
    "FINETUNED_FROM": (("AI_Model",), ("AI_Model",)),
    "DERIVED_FROM":   (ANY_TECH, ANY_TECH),

    # technical relations
    "IMPLEMENTS":     (ARTIFACTS, ("Algorithm", "Method", "Protocol", "API")),
    "USES_ALGORITHM": (ARTIFACTS, ("Algorithm", "Method")),
    "INTEGRATES_WITH": (ARTIFACTS, ARTIFACTS),
    "COMPATIBLE_WITH": (ARTIFACTS, ARTIFACTS),
    "REPLACES":       (ARTIFACTS, ARTIFACTS),
    "COMPETES_WITH":  (ORGS + ARTIFACTS, ORGS + ARTIFACTS),

    # research
    "AUTHORED":       (ACTORS, RESEARCH),
    "INTRODUCED":     (ACTORS + RESEARCH, ANY_TECH),
    "RESEARCHES":     (ACTORS, ANY_TECH + ("Industry",)),
    "EVALUATES":      (ACTORS + RESEARCH, ANY_TECH),

    # geography and market
    "HEADQUARTERED_IN": (ORGS, ("Location",)),
    "LOCATED_IN":     (ORGS + ("Location",), ("Location",)),
    "OPERATES_IN":    (ORGS, ("Industry", "Location")),

    # structure
    "PART_OF":        (ENTITY_TYPES, ENTITY_TYPES),
    "HAS_COMPONENT":  (ARTIFACTS + ORGS, ARTIFACTS),
    "RELATED_TO":     (ENTITY_TYPES, ENTITY_TYPES),
}

RELATIONSHIP_TYPES: tuple[str, ...] = tuple(RELATIONSHIPS)


# ---------------------------------------------------------------------------
# Open predicates
# ---------------------------------------------------------------------------
# The controlled list above is preferred and checked against domain/range. But
# an article states plenty of true things the list has no name for, and
# discarding those was losing real facts. An off-list predicate is kept as a
# plain subject-predicate-object triple: no domain/range check is possible
# (the schema says nothing about it), so it is marked open and trusted less.
#
# A predicate becomes a Neo4j relationship type, and relationship types cannot
# be parameterised in Cypher — they are interpolated into the query string. So
# this is a trust boundary: the pattern below is the whole defence against a
# model emitting a predicate that closes the string and appends a clause.
_SAFE_PREDICATE = re.compile(r"^[A-Z][A-Z0-9_]{1,38}$")

# Predicates that say nothing. "IS", "HAS", "OF" as a bare edge label is noise
# that connects everything to everything and helps no query.
_EMPTY_PREDICATES = frozenset({
    "IS", "IS_A", "ARE", "HAS", "HAVE", "OF", "THE", "A", "AN", "AND", "OR",
    "TO", "IN", "ON", "AT", "BY", "WITH", "FOR", "FROM", "IT", "THIS", "THAT",
})


def normalize_predicate(value: str) -> str:
    """Fold a free-text predicate into a Neo4j-safe relationship type."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (value or "").strip()).strip("_")
    return re.sub(r"_{2,}", "_", cleaned).upper()[:39]


def is_safe_predicate(value: str) -> bool:
    """Whether a predicate may be interpolated into Cypher as a type.

    Deliberately allow-list, not deny-list: anything that is not plainly an
    uppercase identifier is refused, so no quoting or escaping question ever
    arises downstream.
    """
    return bool(_SAFE_PREDICATE.match(value or "")) and value not in _EMPTY_PREDICATES

# RELATED_TO is the escape hatch the model reaches for when it has noticed a
# connection it cannot name. Kept, because dropping it loses real signal, but
# ranked last everywhere so a specific edge always wins.
WEAK_RELATIONSHIPS = frozenset({"RELATED_TO", "PART_OF"})


def is_entity_type(value: str) -> bool:
    return value in ENTITY_TYPES


def is_relationship(value: str) -> bool:
    return value in RELATIONSHIPS


def validate(source_type: str, relation: str, target_type: str) -> tuple[bool, str]:
    """Check one triple against the schema. Returns (ok, reason-if-not)."""
    if not is_entity_type(source_type):
        return False, f"unknown source type {source_type!r}"
    if not is_entity_type(target_type):
        return False, f"unknown target type {target_type!r}"
    if not is_relationship(relation):
        return False, f"unknown relationship {relation!r}"

    domain, range_ = RELATIONSHIPS[relation]
    if source_type not in domain:
        return False, f"{relation} cannot start at {source_type}"
    if target_type not in range_:
        return False, f"{relation} cannot end at {target_type}"
    return True, ""


def outgoing_for(entity_type: str) -> list[dict[str, object]]:
    """Every relationship this type may originate, with its allowed targets.

    Feeds GET /api/ontology and the Ontology Explorer panel.
    """
    out = []
    for relation, (domain, range_) in RELATIONSHIPS.items():
        if entity_type in domain:
            out.append({"relation": relation, "targets": list(range_)})
    return out


def describe() -> dict[str, object]:
    """The whole schema as JSON, for the API and the frontend."""
    return {
        "node_types": [
            {"name": name, "group": group}
            for group, names in (
                ("People", PEOPLE), ("Organizations", ORGS), ("Technology", TECH),
                ("Infrastructure", INFRA), ("Data", DATA), ("Research", RESEARCH),
                ("Context", PLACES), ("Provenance", PROVENANCE),
            )
            for name in names
        ],
        "relationship_types": [
            {"name": relation, "sources": list(domain), "targets": list(range_),
             "weak": relation in WEAK_RELATIONSHIPS}
            for relation, (domain, range_) in RELATIONSHIPS.items()
        ],
        "by_type": {t: outgoing_for(t) for t in ENTITY_TYPES},
    }


# Long type lists are collapsed to a group name in the prompt. Spelling out
# all 17 legal targets of USES cost ~2.5k tokens per call, which put every
# request over Groq's free-tier 8k tokens-per-minute ceiling. Validation is
# unaffected — it still checks the full tuples.
_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ANY_TECH", ANY_TECH),
    ("ARTIFACT", ARTIFACTS),
    ("ACTOR", ACTORS),
    ("TECH", TECH),
    ("INFRA", INFRA),
    ("DATA", DATA),
)


def _short(types: tuple[str, ...]) -> str:
    """Render a type tuple, naming a group instead of listing it when it fits."""
    remaining = set(types)
    parts: list[str] = []
    for name, members in _GROUPS:
        if set(members) <= remaining and len(members) > 2:
            parts.append(name)
            remaining -= set(members)
    parts.extend(sorted(remaining))
    return "|".join(parts) if parts else "any"


def prompt_block(types: Iterable[str] | None = None) -> str:
    """A compact schema rendering for the extraction prompt.

    Sent verbatim on every extraction call, so its size is multiplied by the
    number of windows in the vault. It used to spell out each relation's legal
    source and target types, which cost roughly 700 tokens a call.

    That detail is no longer worth its price. Domain and range are still
    enforced — `validate()` runs on every ontology triple server-side, where it
    is free — and a predicate the model picks that does not fit is no longer
    discarded either: it falls through to an open triple. So the prompt only
    has to name the vocabulary, not teach the type algebra, and the check that
    matters happens where it costs nothing.
    """
    return "\n".join([
        "ENTITY TYPES:",
        "  " + ", ".join(types or ENTITY_TYPES),
        "",
        "PREFERRED RELATIONSHIPS (use one of these whenever one fits):",
        _wrap(RELATIONSHIP_TYPES, width=76, indent="  "),
    ])


def _wrap(items: Iterable[str], width: int, indent: str) -> str:
    """Comma-join into lines, so a long vocabulary stays readable in-prompt."""
    lines: list[str] = []
    current = indent
    for item in items:
        candidate = f"{current}{item}, "
        if len(candidate) > width and current != indent:
            lines.append(current.rstrip())
            current = f"{indent}{item}, "
        else:
            current = candidate
    if current.strip():
        lines.append(current.rstrip().rstrip(","))
    return "\n".join(lines)
