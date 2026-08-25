# Siglum

A *siglum* is the letter-key a critical edition uses to name the manuscript
behind a reading. This is that, for a folder of clipped articles: ask a
question, get an answer, and follow every claim back to the sentence that
justifies it.

```
Chrome tab ──► Clipstack ──► vault/*.md
                                 │
                                 ▼
                          Siglum backend
                    ┌────────────┴────────────┐
                    ▼                         ▼
            chunk → dense + BM25      extract → resolve → validate → upsert
                    │                         │
                Qdrant :6333            Neo4j :7687
                    └────────────┬────────────┘
                                 ▼
                    query → route → dense ∥ BM25 ∥ graph
                          → RRF → rerank → grounded answer + sources
                                 ▼
                          Siglum UI :5173
              (backend + frontend run locally; Docker holds
               only the clipper and the two stores)
```

Two halves that run independently:

- **Clipstack** — the Chrome clipper and its FastAPI writer. Saves pages you're
  logged into as Markdown. Full docs: [docs/clipstack.md](docs/clipstack.md).
- **Siglum** — indexes that vault three ways and answers questions from it.

---

## What you need

| | |
|---|---|
| Python | 3.11+ (3.12 tested) |
| Node | 20+ (22 tested) |
| Docker | for the clipper and the two stores only — backend and frontend run in your own terminals |
| Disk | ~2 GB for the local embedding and reranker models |
| LLM key | free Groq key from [console.groq.com/keys](https://console.groq.com/keys) |

Only graph extraction and answer generation need the key. Ingestion, chunking,
embedding, BM25 and retrieval are entirely local.

---

## Setup

> **Windows PowerShell users:** the commands below are PowerShell. PowerShell
> 5.1 has no `&&` operator and aliases `curl` to `Invoke-WebRequest`, so bash
> one-liners copied from elsewhere will fail. Use `;` to chain, and
> `Invoke-RestMethod` for HTTP.

### The short way

```powershell
.\setup.ps1
```

It checks the toolchain, creates `.env` **only if missing**, installs both
dependency sets, starts the containers, and tells you exactly what is still
wrong. Safe to re-run.

---

### Or step by step

#### 1. Configuration

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The `if` matters. `.env.example` is a blank template — copying it over an
existing `.env` wipes your API key and your clipper token. There is no backup.

Open `.env` and set:

```ini
SIG_VAULT_PATH=./vault          # folder of .md files to index
GROQ_API_KEY=gsk_...            # from console.groq.com/keys
```

Everything else has a working default:

```ini
SIG_QDRANT_URL=http://localhost:6333
SIG_NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

SIG_LLM_PROVIDER=groq                    # groq | anthropic | openai | ollama
SIG_EXTRACT_MODEL=openai/gpt-oss-120b
SIG_ANSWER_MODEL=openai/gpt-oss-120b

SIG_EMBED_MODEL=BAAI/bge-small-en-v1.5   # downloaded on first run
SIG_RERANK_MODEL=BAAI/bge-reranker-base
```

> **Groq model names change.** On `model_not_found`, list what your key reaches:
> ```powershell
> python -c "import os,re;from openai import OpenAI;k=re.search(r'GROQ_API_KEY=(.+)',open('.env').read()).group(1).strip();print([m.id for m in OpenAI(api_key=k,base_url='https://api.groq.com/openai/v1').models.list().data])"
> ```

#### 2. Start the stores

```powershell
docker compose up -d qdrant neo4j
docker compose ps
Invoke-RestMethod http://localhost:6333/collections
```

**If every docker command returns HTTP 500**, the engine service is stopped
even though Docker Desktop looks open. Check:

```powershell
Get-Service com.docker.service
```

If it says `Stopped`, open **PowerShell as Administrator** (Win+X → Terminal
(Admin)) and run:

```powershell
Start-Service com.docker.service
```

Still failing? Quit Docker Desktop from the system tray — right-click, **Quit
Docker Desktop**, not just closing the window — then relaunch it as
Administrator. As a last resort, `wsl --shutdown` from an admin prompt before
relaunching.

#### 3. Dependencies

```powershell
python -m pip install -r backend/requirements.txt
cd frontend
npm install
cd ..
```

#### 4. Run

Two terminals.

```powershell
python -m uvicorn backend.app.main:app --port 8000 --reload
```

```powershell
cd frontend
npm run dev
```

Open **http://localhost:5173**.

#### 5. Index the vault

First run downloads the embedding models (~500 MB); allow a few minutes.

In the UI: **Knowledge base** → **Scan vault**, then **Scan and build graph**.

Or from PowerShell:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/ingest `
  -ContentType 'application/json' -Body '{"build_graph": true}'
```

Graph extraction costs one LLM call per ~550-word section and takes minutes.
Vector and BM25 indexing is local and fast.

---

## The three pages

**Chat** — question in, streamed answer out. Claims carry bracketed keys;
`N sources` under each answer expands to the passages behind them, and clicking
a key opens that list on the right row.

**Knowledge base** — everything the clipper wrote into the vault, plus the two
buttons that index it: **Scan vault** (chunk + embed, local and free) and
**Scan and build graph** (adds LLM entity extraction).

**Graph** — the force plate. Search entities, click a node for its source
documents, click an **edge** for every sentence that created it.

The theme toggle (top-left) switches light and dark; the choice is remembered.

---

## How it works

**Ingestion is idempotent.** A document's identity is the SHA-256 of its body
*excluding* frontmatter — re-clipping an article bumps its `clipped:` timestamp
but not its hash, so it is not reprocessed. Unchanged files never reach the
embedder, the extractor, or Neo4j. A second `ingest` run over 24 documents
takes ~2 s versus ~60 s for the first.

**Chunking follows the document.** Markdown headings first, then paragraphs.
Code fences are atomic — a `#` inside one is not a heading. Each chunk keeps
its heading path (`Training Infrastructure › Costs`), which is prepended before
embedding and shown in citations.

**Retrieval is routed, not blanket.** A deterministic classifier picks one of
six plans from the query's grammar — no LLM round-trip:

| Query | Type | Weights (dense/bm25/graph) |
|---|---|---|
| "advantages of GraphRAG?" | semantic | 0.70 / 0.20 / 0.10 |
| "which article mentioned HNSW?" | lexical | 0.20 / 0.70 / 0.10 |
| "what does OpenAI use?" | entity_lookup | 0.25 / 0.15 / 0.60 |
| "which model powers ChatGPT?" | relationship | 0.20 / 0.10 / 0.70 |
| "who developed the model that powers X?" | multi_hop | 0.25 / 0.15 / 0.60, 2 hops |
| "compare how companies use vector DBs" | complex | 0.40 / 0.25 / 0.35 |

All three paths run in parallel, fuse with weighted Reciprocal Rank Fusion
(scores from different systems are not comparable, ranks are), deduplicate,
then a cross-encoder reranks the survivors down to the final evidence.

**The LLM never writes to Neo4j.** It proposes JSON; Pydantic checks the shape;
the ontology checks every triple's domain and range; entity resolution decides
what is already a node; only then is anything upserted. `AI_Model DEVELOPED
Organization` is rejected because the schema says `DEVELOPED` starts at an actor.

**Provenance survives.** Each relationship stores a list of evidence entries —
document, chunk, verbatim sentence, confidence, timestamp. Three articles
asserting the same fact leave three entries on one edge, not one overwrite.

Tune any of it live in `backend/app/config/tuning.yaml`; it is re-read on change
without a restart.

---

## Testing

Each phase verifies itself against the real vault and real stores.

```powershell
python -m backend.tests.test_phase1   # config, stores, registry idempotency
python -m backend.tests.test_phase2   # frontmatter, hashing, chunking
python -m backend.tests.test_phase3   # ingestion, dense + BM25, idempotency
python -m backend.tests.test_phase4   # ontology, graph upsert, provenance
python -m backend.tests.test_phase5   # routing, fusion, reranking, pipeline
```

Module self-checks need nothing running:

```powershell
python -m backend.app.graph.resolver     # entity resolution
python -m backend.app.retrieval.query    # query routing
python -m backend.app.retrieval.fusion   # RRF
```

Retrieval debugging without generation:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/search `
  -ContentType 'application/json' -Body '{"query":"OpenRouter","top_k":5}' |
  ConvertTo-Json -Depth 6
```

Every answered query writes its full trace to `query_log` in
`backend/data/registry.db`; `GET /api/queries` reads them back.

---

## API

```
POST   /api/ingest                 scan the vault; build_graph:true also extracts
POST   /api/graph/build            extraction only
GET    /api/documents              indexed documents
GET    /api/sources/{id}           one document with its chunks
POST   /api/search                 retrieval, no generation (debug)
POST   /api/chat                   grounded answer; SSE by default
GET    /api/conversations          thread list
GET    /api/graph                  filtered slice for the canvas
GET    /api/graph/node/{id}        entity + neighbourhood
GET    /api/graph/edge             ?source=&relation=&target= — all evidence
GET    /api/ontology               the schema
GET    /api/stats                  counts for the sidebar
GET    /api/queries                retrieval traces
```

Interactive docs at http://localhost:8000/docs.

---

## Layout

```
extension/            Chrome MV3 clipper
server/               Clipstack writer (port 8765) — unchanged
vault/                your .md files

backend/
  app/
    config/           settings.py, tuning.yaml
    ingestion/        vault.py, chunker.py, pipeline.py
    vector/           index.py — Qdrant dense + sparse
    ontology/         schema.py — 19 entity types, 38 relationships
    extraction/       models.py (validation), extractor.py
    graph/            resolver.py, store.py, pipeline.py
    retrieval/        query.py, graph_retrieval.py, fusion.py, pipeline.py
    reranking/        reranker.py
    generation/       llm.py, context.py, answer.py
    services/         stores.py, registry.py
    api/routes.py
  tests/              test_phase1..5
  data/registry.db    document state + query traces (created on first run)

frontend/src/
  App.tsx             shell, nav, threads
  api.ts              client + SSE reader
  normalize.ts        citation-dialect normalisation
  styles.css          the whole design system
  components/         marks.tsx, Prose.tsx, Apparatus.tsx, Plate.tsx
  pages/              Chat.tsx, Graph.tsx, Vault.tsx
```

---

## Troubleshooting

**`model_not_found`** — your Groq key cannot reach that model. List the real
ones with the snippet in step 1 and update `SIG_EXTRACT_MODEL` /
`SIG_ANSWER_MODEL`.

**Empty answers from a reasoning model** — `gpt-oss`, `o1` and `qwen3` spend
`max_tokens` on reasoning *before* emitting content, so a tight budget returns
nothing. `llm.py` adds headroom automatically; if you swap in another reasoning
model, add its name to `REASONING_MODELS`.

**`rate_limit_exceeded` (413) during extraction** — Groq's free tier allows
8000 tokens/minute. Extraction already splits an oversized window and retries;
to cut requests further, lower `WINDOW_WORDS` in `extraction/extractor.py`.

**Nothing on the graph page** — the plate shows only entities that have at
least one relationship. Search finds unconnected ones. If it is genuinely
empty, run **Scan and build graph**.

**Every docker command returns HTTP 500** — Docker Desktop's window can be
open while its engine service is stopped. `Get-Service com.docker.service`; if
it is `Stopped`, run `Start-Service com.docker.service` from an **Administrator**
PowerShell. If that is refused, quit Docker Desktop from the tray and relaunch
it as Administrator. Your data survives; both stores use named volumes.

**`The token '&&' is not a valid statement separator`** — you are in Windows
PowerShell 5.1, which has no `&&`. Chain with `;`, or run the commands on
separate lines.

**`curl` prompts for `Uri:`** — in PowerShell `curl` is an alias for
`Invoke-WebRequest`, which takes different flags. Use `Invoke-RestMethod <url>`.

**Neo4j already has data from another tool** — Siglum labels every node it
creates `:SIG` and scopes every query to it, so it shares a database safely.

**Cannot reach the backend** — the UI proxies `/api` to `127.0.0.1:8000`. If
you moved the port, set `VITE_API` in `frontend/.env`.

---

## What this deliberately does not do

No auth, no multi-user, no cloud deployment — it binds to localhost because it
indexes your reading. No OCR or PDF ingestion; the vault is Markdown. No
incremental graph updates on a timer; extraction runs when you ask for it.
