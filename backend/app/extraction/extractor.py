"""
LLM extraction.

Chunks are grouped back into section-sized windows before extraction. A
retrieval chunk is deliberately small; a 300-word window is too little context
to tell whether "the company" means OpenAI or Microsoft. Grouping also cuts
API calls, which matters on a free tier.

The model returns JSON only. It never touches Neo4j — its output goes through
`Extraction.from_raw` (shape + ontology validation) and then entity
resolution before anything is written.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Sequence

from ..config.settings import get_settings
from ..generation import llm
from ..models.schemas import Chunk
from ..ontology import schema
from .models import Extraction

log = logging.getLogger("siglum.extraction")

WINDOW_WORDS = 550

# The provider bills the whole reserved budget against its per-minute ceiling,
# not the tokens actually returned. One window's JSON is a few hundred tokens,
# so the default 4096 floor was spending half of Groq's free 8k TPM on output
# that never arrives — which is what made most windows fail with a 413.
EXTRACT_MAX_TOKENS = 1400
EXTRACT_REASONING_FLOOR = 2048

# Fenced blocks are stripped before extraction only. In an architecture article
# they are ASCII diagrams, and their box labels ("API Gateway", "Shard Router",
# "Object Store") read to the model as proper nouns — so it emits a node per box
# and no edges, because the arrows joining them are art, not sentences. Prose is
# where relationships are actually stated. The blocks stay in the text that gets
# chunked and embedded; retrieval genuinely wants them.
FENCE = re.compile(r"```.*?```", re.DOTALL)

# Any line carrying a box-drawing or arrow glyph is diagram, not prose — those
# characters do not occur in ordinary writing. Matching on them alone is
# deliberate: a class that also caught `-`, `*`, `>` or `|` would strip markdown
# lists, blockquotes and tables, which are prose and often carry the facts.
BOX_ART = re.compile(r"(?m)^.*[│┌└├─┼┐┘┤┬┴▼▲►◄╔╗╚╝║═].*$")


def prose_only(text: str) -> str:
    """Drop fenced blocks and loose box-drawing art, keeping the sentences."""
    return BOX_ART.sub("", FENCE.sub("\n", text)).strip()

SYSTEM = (
    "You extract a knowledge graph about AI and technology from article text. "
    "You output JSON only, with no commentary. You never invent facts: every "
    "relationship must be supported by a sentence you copy verbatim from the "
    "text into its evidence field."
)

PROMPT = """Extract entities and relationships from the article section below.

{ontology}

RULES
- Use ONLY the entity types listed above. An unknown entity type is discarded.
- PREFER a relationship from the list above. Reach for one every time one fits,
  even loosely — a preferred relation is worth more than a precise invention.
- ONLY IF none fits, write your own predicate as a short UPPER_SNAKE verb
  phrase and keep the triple honest: subject -PREDICATE-> object, where the
  subject does the acting. "MITIGATES", "SCALES_WITH", "BOTTLENECKED_BY".
  Never a bare "IS", "HAS" or "OF" — those connect everything and mean nothing.
- Every relationship's source and target MUST also appear in your entities list.
- `evidence` must be a sentence copied verbatim from the text. No paraphrasing.
- `confidence`: 0.9+ if the text states it outright, 0.7 if strongly implied, below 0.6 if you are guessing. Do not guess.
- Name entities canonically: "OpenAI" not "the company", "GPT-4" not "the model".
- Prefer named things — products, companies, models, libraries, databases,
  protocols, standards. A bare technique word ("retrieval", "relevance",
  "classification", "embedding model") is only worth extracting when the text
  ties it to something else; on its own it is noise.

FIND THE EDGES. Entities alone are not a graph. After listing the entities in
this section, re-read it and ask what it says connects them. Technical writing
states this constantly even when it names no people or companies:
- "we store vectors in Qdrant and metadata in Postgres"
    -> Qdrant INTEGRATES_WITH Postgres
- "Qdrant supports HNSW indexing"
    -> Qdrant USES_ALGORITHM HNSW
- "documents are queued through Kafka before embedding"
    -> Kafka POWERS the pipeline it feeds, if that thing is named
- "Elastic handles BM25 while the vector layer handles semantics"
    -> Elastic USES_ALGORITHM BM25
USES, BUILT_WITH, INTEGRATES_WITH, HOSTED_ON, IMPLEMENTS, USES_ALGORITHM,
POWERS, REPLACES, COMPETES_WITH, PART_OF and HAS_COMPONENT are the relations
that fit architecture prose. Reach for them before giving up on a section.

If the section genuinely names no technologies — it is pseudocode, a diagram,
or pure opinion — return empty lists. That is a correct answer.

ARTICLE: {title}
SECTION: {heading}

TEXT
\"\"\"
{text}
\"\"\"

Return JSON exactly like this:
{{
  "entities": [
    {{"name": "Qdrant", "type": "Database", "description": "Vector database", "aliases": []}},
    {{"name": "HNSW", "type": "Algorithm", "description": "Graph-based ANN index"}}
  ],
  "relationships": [
    {{"source": "Qdrant", "relation": "USES_ALGORITHM", "target": "HNSW", "confidence": 0.95,
      "evidence": "Qdrant supports HNSW indexing out of the box."}}
  ]
}}"""


def windows(chunks: Sequence[Chunk], max_words: int = WINDOW_WORDS) -> list[list[Chunk]]:
    """Group consecutive chunks into extraction windows.

    A new window starts when the top-level heading changes or the word budget
    is spent, so a window is a coherent part of one argument.
    """
    groups: list[list[Chunk]] = []
    current: list[Chunk] = []
    words = 0
    section = None

    for chunk in chunks:
        top = chunk.heading_path[0] if chunk.heading_path else ""
        count = len(chunk.text.split())
        if current and (top != section or words + count > max_words):
            groups.append(current)
            current, words = [], 0
        current.append(chunk)
        words += count
        section = top

    if current:
        groups.append(current)
    return groups


def _call_with_retry(prompt: str) -> dict:
    """One extraction call, waiting out a per-minute rate limit.

    A window is a whole section of an article. Dropping it on the first 429
    loses every fact in it, and on a free tier a 429 usually clears in under a
    minute — so waiting the stated pause beats losing the section. A daily cap
    reports itself the same way but names a pause far past the ceiling, which
    ends the loop instead of stalling the build behind it.
    """
    last: llm.LLMError | None = None
    for attempt in range(llm.RATE_LIMIT_ATTEMPTS):
        try:
            return llm.complete_json(
                prompt, system=SYSTEM,
                model=get_settings().extract_model,
                max_tokens=EXTRACT_MAX_TOKENS,
                reasoning_floor=EXTRACT_REASONING_FLOOR,
            )
        except llm.LLMError as exc:
            last = exc
            message = str(exc)
            if not llm._rate_limited(message) or attempt == llm.RATE_LIMIT_ATTEMPTS - 1:
                raise
            pause = llm._retry_after(message)
            if pause is None or pause > llm.MAX_BACKOFF_SECONDS:
                raise
            log.info("rate limited, waiting %.1fs before retry %d", pause, attempt + 2)
            time.sleep(pause + 1)
    raise last if last else llm.LLMError("extraction failed")


def extract_window(chunks: Sequence[Chunk], depth: int = 0) -> Extraction:
    """Run one extraction call over one window.

    On a request-too-large refusal the window is halved and each half retried.
    Free-tier token-per-minute ceilings are low enough that a long section can
    exceed one in a single call, and dropping the section would silently lose
    every fact in it — the failure mode this pipeline exists to avoid.
    """
    if not chunks:
        return Extraction()

    text = prose_only("\n\n".join(c.text for c in chunks))
    heading = " > ".join(chunks[0].heading_path) or "(intro)"

    # A window that was nothing but a diagram has no prose left to mine, and
    # calling the model on the remnants is how "Shard Router" became a node.
    if len(text.split()) < 25:
        log.info("window %r is all diagram/code, skipping extraction", heading)
        return Extraction()

    prompt = PROMPT.format(
        ontology=schema.prompt_block(),
        title=chunks[0].title,
        heading=heading,
        text=text[:12000],
    )

    try:
        raw = _call_with_retry(prompt)
    except llm.LLMError as exc:
        too_large = "413" in str(exc) or "too large" in str(exc).lower()
        if too_large and len(chunks) > 1 and depth < 3:
            middle = len(chunks) // 2
            log.info("window %r too large, splitting %d chunks", heading, len(chunks))
            first = extract_window(chunks[:middle], depth + 1)
            second = extract_window(chunks[middle:], depth + 1)
            return Extraction(
                entities=first.entities + second.entities,
                relationships=first.relationships + second.relationships,
                rejected=first.rejected + second.rejected,
            )
        log.warning("extraction failed for %r: %s", heading, exc)
        return Extraction(rejected=[f"llm: {exc}"])

    result = Extraction.from_raw(raw)
    log.info("extracted %s: %d entities, %d relationships, %d rejected",
             heading, len(result.entities), len(result.relationships), len(result.rejected))
    for reason in result.rejected[:5]:
        log.debug("  rejected: %s", reason)
    return result


def extract_document(chunks: Sequence[Chunk]) -> tuple[Extraction, list[tuple[Extraction, list[Chunk]]]]:
    """Extract a whole document.

    Returns the merged extraction plus per-window results, because provenance
    needs to know which chunk each relationship came from.
    """
    merged = Extraction()
    per_window: list[tuple[Extraction, list[Chunk]]] = []

    for window in windows(chunks):
        result = extract_window(window)
        per_window.append((result, list(window)))
        merged.entities.extend(result.entities)
        merged.relationships.extend(result.relationships)
        merged.rejected.extend(result.rejected)

    return merged, per_window
