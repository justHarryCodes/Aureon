"""SQLite storage for conversations, long-term memories and knowledge chunks.

Everything lives in one local file. Vector search is a numpy cosine scan, which is
fast enough for a personal assistant's scale (tens of thousands of rows) and avoids
loading native SQLite extensions on Windows.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embeddings import Embedder

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    title TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL DEFAULT 'fact',
    content TEXT NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embedding BLOB,
    embed_model TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    title TEXT NOT NULL,
    project TEXT,
    sha256 TEXT NOT NULL,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    project TEXT,
    idx INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB,
    embed_model TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_chunks_project ON chunks(project);
"""

DUPLICATE_THRESHOLD = 0.92


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MemoryItem:
    id: int
    kind: str
    content: str
    created_at: str
    score: float = 0.0


@dataclass
class ChunkHit:
    id: int
    document_title: str
    project: str | None
    content: str
    score: float


class MemoryStore:
    def __init__(self, db_path: str | Path, embedder: Embedder) -> None:
        self.embedder = embedder
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---- vectors -----------------------------------------------------------
    @staticmethod
    def _to_blob(vector: np.ndarray) -> bytes:
        return np.asarray(vector, dtype=np.float32).tobytes()

    @staticmethod
    def _from_blob(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    def _rank(self, query: str, rows: list[sqlite3.Row], k: int) -> list[tuple[sqlite3.Row, float]]:
        if not rows:
            return []
        query_vec = self.embedder.embed_one(query)
        matrix = np.stack([self._from_blob(r["embedding"]) for r in rows])
        scores = matrix @ query_vec
        order = np.argsort(-scores)[:k]
        return [(rows[i], float(scores[i])) for i in order]

    def reindex(self) -> int:
        """Re-embed rows saved with a different embedder (for example after installing fastembed)."""
        updated = 0
        for table in ("memories", "chunks"):
            with self._lock:
                rows = self.db.execute(
                    f"SELECT id, content FROM {table} WHERE embed_model IS NOT ?", (self.embedder.name,)
                ).fetchall()
            for start in range(0, len(rows), 64):
                batch = rows[start : start + 64]
                vectors = self.embedder.embed([r["content"] for r in batch])
                with self._lock:
                    self.db.executemany(
                        f"UPDATE {table} SET embedding = ?, embed_model = ? WHERE id = ?",
                        [(self._to_blob(v), self.embedder.name, r["id"]) for r, v in zip(batch, vectors)],
                    )
                    self.db.commit()
                updated += len(batch)
        return updated

    # ---- conversations -----------------------------------------------------
    def new_conversation(self, title: str | None = None) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO conversations (started_at, title) VALUES (?, ?)", (_now(), title)
            )
            self.db.commit()
            return int(cur.lastrowid)

    def add_message(self, conversation_id: int, role: str, content: str) -> None:
        with self._lock:
            self.db.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, _now()),
            )
            self.db.commit()

    def recent_messages(self, conversation_id: int, limit: int = 12) -> list[tuple[str, str]]:
        with self._lock:
            rows = self.db.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [(r["role"], r["content"]) for r in reversed(rows)]

    # ---- long-term memories ------------------------------------------------
    def add_memory(self, content: str, kind: str = "fact", source: str | None = None) -> int:
        """Save a memory, or refresh a near-identical one instead of duplicating it."""
        content = content.strip()
        if not content:
            raise ValueError("memory content is empty")
        vector = self.embedder.embed_one(content)
        with self._lock:
            existing = self.search_memories(content, k=1)
            if existing and existing[0].score >= DUPLICATE_THRESHOLD:
                self.db.execute(
                    "UPDATE memories SET content = ?, updated_at = ?, embedding = ? WHERE id = ?",
                    (content, _now(), self._to_blob(vector), existing[0].id),
                )
                self.db.commit()
                return existing[0].id
            cur = self.db.execute(
                "INSERT INTO memories (kind, content, source, created_at, updated_at, embedding, "
                "embed_model) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, content, source, _now(), _now(), self._to_blob(vector), self.embedder.name),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def search_memories(self, query: str, k: int = 5, min_score: float = 0.0) -> list[MemoryItem]:
        with self._lock:
            rows = self.db.execute(
                "SELECT id, kind, content, created_at, embedding FROM memories WHERE embed_model = ?",
                (self.embedder.name,),
            ).fetchall()
        return [
            MemoryItem(r["id"], r["kind"], r["content"], r["created_at"], score)
            for r, score in self._rank(query, rows, k)
            if score >= min_score
        ]

    def list_memories(self) -> list[MemoryItem]:
        with self._lock:
            rows = self.db.execute(
                "SELECT id, kind, content, created_at FROM memories ORDER BY id DESC"
            ).fetchall()
        return [MemoryItem(r["id"], r["kind"], r["content"], r["created_at"]) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock:
            cur = self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self.db.commit()
            return cur.rowcount > 0

    # ---- knowledge ---------------------------------------------------------
    def find_document(self, sha256: str, project: str | None) -> int | None:
        with self._lock:
            row = self.db.execute(
                "SELECT id FROM documents WHERE sha256 = ? AND project IS ?", (sha256, project)
            ).fetchone()
        return int(row["id"]) if row else None

    def add_document(self, path: str, title: str, project: str | None, sha256: str, chunks: list[str]) -> int:
        vectors = self.embedder.embed(chunks) if chunks else np.zeros((0, self.embedder.dim))
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO documents (path, title, project, sha256, added_at) VALUES (?, ?, ?, ?, ?)",
                (path, title, project, sha256, _now()),
            )
            doc_id = int(cur.lastrowid)
            self.db.executemany(
                "INSERT INTO chunks (document_id, project, idx, content, embedding, embed_model) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (doc_id, project, i, text, self._to_blob(vec), self.embedder.name)
                    for i, (text, vec) in enumerate(zip(chunks, vectors))
                ],
            )
            self.db.commit()
        return doc_id

    def list_documents(self, project: str | None = None) -> list[dict]:
        sql = (
            "SELECT d.id, d.title, d.path, d.project, d.added_at, COUNT(c.id) AS chunks "
            "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id"
        )
        params: tuple = ()
        if project is not None:
            sql += " WHERE d.project IS ?"
            params = (project,)
        sql += " GROUP BY d.id ORDER BY d.id DESC"
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    def delete_document(self, document_id: int) -> bool:
        with self._lock:
            cur = self.db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self.db.commit()
            return cur.rowcount > 0

    def list_projects(self) -> list[str]:
        with self._lock:
            rows = self.db.execute(
                "SELECT DISTINCT project FROM documents WHERE project IS NOT NULL ORDER BY project"
            ).fetchall()
        return [r["project"] for r in rows]

    def search_chunks(
        self, query: str, project: str | None = None, k: int = 4, min_score: float = 0.0
    ) -> list[ChunkHit]:
        """Search general knowledge plus, when given, one project's knowledge."""
        sql = (
            "SELECT c.id, c.project, c.content, c.embedding, d.title FROM chunks c "
            "JOIN documents d ON d.id = c.document_id WHERE c.embed_model = ? "
            "AND (c.project IS NULL"
        )
        params: list = [self.embedder.name]
        if project:
            sql += " OR c.project = ?"
            params.append(project)
        sql += ")"
        with self._lock:
            rows = self.db.execute(sql, params).fetchall()
        return [
            ChunkHit(r["id"], r["title"], r["project"], r["content"], score)
            for r, score in self._rank(query, rows, k)
            if score >= min_score
        ]
