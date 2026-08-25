# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + Vite + TypeScript (user-specified). Talks to the existing FastAPI
backend at `backend/` over REST and SSE. Deliberately not Next.js: there is no
server-rendering requirement, the backend already owns every route, and the app
runs on localhost against local stores.

## Users

One researcher, working alone on their own machine, reading about AI and
technology. They clip articles all week with a browser extension and
accumulate a vault faster than they can re-read it. The job is recall with
proof: "I read something about why retrieval quality gates enterprise RAG —
what was it, and where exactly did I read it?"

Built single-user, but nothing in the interface assumes *which* user. No
accounts, no auth, no sharing. Copy stays user-neutral ("the vault", not "my
vault") so a later multi-user version is not a rewrite of every string.

## Product Purpose

Siglum turns a folder of clipped Markdown articles into three parallel,
queryable representations — dense vectors, BM25, and a property graph — and
answers questions from them with every source shown.

Success is not "the answer sounded good". Success is that the researcher can
see which article, which paragraph, and which extracted relationship produced
each claim, and can disagree with any of them. An answer whose provenance
cannot be inspected has failed even when it is correct.

## Positioning

Most personal-knowledge tools do vector search over notes and cite documents.
Siglum also maintains an ontology-validated property graph, so it can answer
relationship and multi-hop questions ("who developed the model that powers this
product?") that similarity search structurally cannot — and it can show the
traversal path it walked to get there.

The differentiator a neighbouring product could not truthfully copy: every
graph edge stores the verbatim sentence that created it, from every document
that asserted it. The graph is auditable down to the source sentence, not just
the source file.

## Operating Context

The vault is a live folder that grows while the app is open — the Chrome
clipper writes into it independently. Documents are Markdown with YAML
frontmatter (`title, source, author, published, clipped, tags, category,
subcategory`).

The vault is genuinely mixed: alongside AI and technology articles it contains
cricket scores, Indian politics, and news clipped in passing. Roughly 11 of 24
documents qualify for graph extraction. The interface must treat off-topic and
skipped documents as a normal, permanent state, not an error to be resolved.

Retrieval takes 2–20 seconds. Graph extraction takes minutes and costs API
calls. Neither is instant, and the interface cannot pretend otherwise.

## Capabilities and Constraints

Three surfaces:

- **Chat** — ask a question, stream a grounded answer, inspect every source.
  Conversations persist across sessions and are listed and resumable in the
  sidebar.
- **Knowledge Graph** — filter by node and relationship type, search entities,
  focus a node and expand its neighbourhood, inspect any node or edge, and read
  the evidence behind any relationship. Includes an Ontology Explorer showing
  the schema itself, separate from the live graph.
- **Vault** — what is indexed, what was skipped and why, what qualifies for
  graph extraction; trigger ingestion and graph building, with progress.

Backend facts the UI must respect:

- Answers carry numbered citations that map to a `sources` array; a source
  knows which retrieval methods found it (`dense`, `bm25`, `graph`, or several).
- Graph paths come back as node/relationship sequences with evidence attached.
- A `retrieval_summary` explains which paths ran and how many candidates
  survived each stage. This is retrieval transparency, not model reasoning.
- Graph extraction requires an LLM API key; the vault surface must degrade
  honestly when one is absent rather than failing opaquely.
- The graph can be empty. A fresh install has zero nodes, and that is a valid
  state the graph page must handle as a first-run condition.

Terminology, fixed by the backend and not to be renamed in the UI: document,
chunk, entity, relationship, evidence, ontology, dense, BM25, graph, hop.

## Brand Commitments

Name: **Siglum**. No existing logo, wordmark, palette, or type choices — this
build establishes them. No brand assets exist to preserve.

## Evidence on Hand

Real, in this repository:

- 24 indexed documents, 284 chunks in Qdrant (`vault/`).
- A working ontology: 19 entity types, 38 relationship types
  (`backend/app/ontology/schema.py`), renderable as-is in the Ontology Explorer.
- Live retrieval traces with genuine numbers — dense/BM25 overlap of 2/10,
  reranker separation of 0.997 vs 0.000, BM25 scoring `OpenRouter` at 6.1.

Not on hand, and must not be fabricated: user testimonials, benchmarks against
other tools, adoption or performance claims, pricing, licensing, deployment
guarantees. There are no other users to quote.

## Product Principles

1. **Provenance is the product.** Any claim the interface renders must be
   traceable to a source in one click. Never present a synthesized statement
   with the same visual weight as a sourced one.
2. **Show the machinery honestly.** Which retrieval paths ran, what got
   rejected, what was skipped and why. Retrieval transparency is a feature;
   hidden model reasoning is not, and is never exposed.
3. **Doubt is a supported action.** The user must be able to reach the evidence
   behind any relationship and conclude it is wrong. Design for disagreement.
4. **Density without noise.** This is a research tool used for long sessions by
   someone who wants information on screen, not a dashboard of decorative
   cards.
5. **Slow operations tell the truth.** Retrieval and extraction take real time.
   Show real progress and real stage names rather than an indeterminate spinner.

## Accessibility & Inclusion

Long reading sessions, often at night — dark mode is the primary theme, not an
afterthought, and must be genuinely comfortable rather than pure black on pure
white. Keyboard operation for the chat loop and graph navigation. Retrieval
method must never be signalled by color alone, since the badges distinguishing
dense/BM25/graph carry real meaning.
