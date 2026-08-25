"""
Document registry.

The single source of truth for "have I already processed this file, and was it
the same bytes?". Idempotent ingestion hangs off this table: if the content
hash is unchanged we skip the file entirely, which is what stops re-runs from
duplicating chunks, vectors, nodes and relationships.

sqlite3 from the stdlib. This is a per-file bookkeeping table on one machine;
an ORM and a migration framework would be more code than the thing they manage.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

log = logging.getLogger("siglum.registry")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id     TEXT PRIMARY KEY,
    path            TEXT NOT NULL UNIQUE,
    title           TEXT NOT NULL DEFAULT '',
    url             TEXT NOT NULL DEFAULT '',
    source          TEXT NOT NULL DEFAULT '',
    author          TEXT NOT NULL DEFAULT '',
    published_date  TEXT NOT NULL DEFAULT '',
    category        TEXT NOT NULL DEFAULT '',
    subcategory     TEXT NOT NULL DEFAULT '',
    tags            TEXT NOT NULL DEFAULT '[]',
    content_hash    TEXT NOT NULL,
    word_count      INTEGER NOT NULL DEFAULT 0,
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    graph_extracted INTEGER NOT NULL DEFAULT 0,
    ingested_at     TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

-- Retrieval traces. Phase 8 reads these; phases 5-6 write them. Kept in the
-- registry rather than a log file so failure analysis is a SQL query.
CREATE TABLE IF NOT EXISTS query_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    query      TEXT NOT NULL,
    trace      TEXT NOT NULL
);

-- Conversations. Stored server-side rather than in the browser so history
-- belongs to the vault, not to whichever browser happened to ask.
CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    payload         TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Registry:
    """Thread-safe sqlite wrapper. One connection, one lock, short transactions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # -- documents --------------------------------------------------------

    def get(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return _row_to_dict(row) if row else None

    def hash_of(self, document_id: str) -> str | None:
        """The stored content hash, or None if this document is new."""
        record = self.get(document_id)
        return record["content_hash"] if record else None

    def upsert(self, meta: dict[str, Any], chunk_count: int = 0) -> None:
        """Insert or refresh a document row, preserving its original ingest time."""
        now = _now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, path, title, url, source, author, published_date,
                    category, subcategory, tags, content_hash, word_count,
                    chunk_count, ingested_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(document_id) DO UPDATE SET
                    path            = excluded.path,
                    title           = excluded.title,
                    url             = excluded.url,
                    source          = excluded.source,
                    author          = excluded.author,
                    published_date  = excluded.published_date,
                    category        = excluded.category,
                    subcategory     = excluded.subcategory,
                    tags            = excluded.tags,
                    content_hash    = excluded.content_hash,
                    word_count      = excluded.word_count,
                    chunk_count     = excluded.chunk_count,
                    updated_at      = excluded.updated_at,
                    graph_extracted = CASE
                        WHEN documents.content_hash != excluded.content_hash THEN 0
                        ELSE documents.graph_extracted END
                """,
                (
                    meta["document_id"], meta["path"], meta.get("title", ""),
                    meta.get("url", ""), meta.get("source", ""), meta.get("author", ""),
                    meta.get("published_date", ""), meta.get("category", ""),
                    meta.get("subcategory", ""), json.dumps(meta.get("tags", [])),
                    meta["content_hash"], meta.get("word_count", 0),
                    chunk_count, now, now,
                ),
            )

    def mark_graph_extracted(self, document_id: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE documents SET graph_extracted = 1, updated_at = ? WHERE document_id = ?",
                (_now(), document_id),
            )

    def delete(self, document_id: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def all_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def known_paths(self) -> dict[str, str]:
        """path -> document_id, for detecting files deleted from the vault."""
        with self._lock:
            rows = self._conn.execute("SELECT path, document_id FROM documents").fetchall()
        return {r["path"]: r["document_id"] for r in rows}

    def stats(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                """SELECT COUNT(*) AS documents,
                          COALESCE(SUM(chunk_count), 0) AS chunks,
                          COALESCE(SUM(graph_extracted), 0) AS graph_documents
                   FROM documents"""
            ).fetchone()
        return {k: int(row[k]) for k in row.keys()}

    # -- query log --------------------------------------------------------

    def log_query(self, query: str, trace: dict[str, Any]) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO query_log (created_at, query, trace) VALUES (?,?,?)",
                (_now(), query, json.dumps(trace, default=str)),
            )
            return int(cur.lastrowid or 0)

    def recent_queries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            record = _row_to_dict(r)
            record["trace"] = json.loads(record["trace"])
            out.append(record)
        return out

    # -- conversations ----------------------------------------------------

    def add_message(self, conversation_id: str, role: str, content: str,
                    payload: dict[str, Any] | None = None) -> None:
        """Append a message, creating the conversation and naming it if new."""
        now = _now()
        title = _title_from(content) if role == "user" else "Untitled"
        with self._tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO conversations (id, title, created_at, updated_at) "
                "VALUES (?,?,?,?)",
                (conversation_id, title, now, now),
            )
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, payload, created_at) "
                "VALUES (?,?,?,?,?)",
                (conversation_id, role, content, json.dumps(payload or {}, default=str), now),
            )
            # Name the thread from its first question rather than asking the
            # user to title it. Later messages only bump recency.
            conn.execute(
                "UPDATE conversations SET updated_at = ?, "
                "title = CASE WHEN title IN ('', 'Untitled') THEN ? ELSE title END "
                "WHERE id = ?",
                (now, title, conversation_id),
            )

    def conversations(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT c.*, COUNT(m.id) AS message_count
                   FROM conversations c
                   LEFT JOIN messages m ON m.conversation_id = c.id
                   GROUP BY c.id ORDER BY c.updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            head = self._conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not head:
                return None
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()

        messages = []
        for row in rows:
            record = dict(row)
            try:
                record["payload"] = json.loads(record["payload"])
            except (TypeError, json.JSONDecodeError):
                record["payload"] = {}
            messages.append(record)
        return {**dict(head), "messages": messages}

    def delete_conversation(self, conversation_id: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _title_from(text: str, limit: int = 60) -> str:
    """First line of the opening question, trimmed to a sidebar-sized label."""
    line = " ".join((text or "").split())
    if len(line) <= limit:
        return line or "Untitled"
    return line[: line.rfind(" ", 0, limit) or limit] + "…"


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    if "tags" in record:
        try:
            record["tags"] = json.loads(record["tags"])
        except (TypeError, json.JSONDecodeError):
            record["tags"] = []
    return record
