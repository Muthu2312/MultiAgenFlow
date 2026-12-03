"""SQLite-backed document store, chunker, and keyword/TF-IDF retriever."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks aligned on whitespace when possible."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start + overlap, end)
            if split_at > start:
                end = split_at
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class DocumentStore:
    """Thread-safe SQLite document store with chunking and TF-IDF search."""

    def __init__(self, db_path: Path | None = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.resolved_sqlite_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    doc_type TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS processing_audit (
                    audit_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    doc_id TEXT,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )

    def ingest_document(
        self,
        title: str,
        content: str,
        doc_type: str = "general",
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a document and its indexed chunks."""
        resolved_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        meta_json = json.dumps(metadata or {})
        chunks = chunk_text(content)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (doc_id, title, doc_type, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (resolved_id, title, doc_type, content, meta_json, now),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (resolved_id,))
            for idx, chunk in enumerate(chunks):
                tokens = _tokenize(chunk)
                conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, content, tokens_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (f"{resolved_id}_c{idx}", resolved_id, idx, chunk, json.dumps(tokens)),
                )

        return {
            "doc_id": resolved_id,
            "title": title,
            "doc_type": doc_type,
            "chunk_count": len(chunks),
            "char_count": len(content),
            "created_at": now,
        }

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Retrieve a single document by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT doc_id, title, doc_type, content, metadata_json, created_at FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "doc_id": row["doc_id"],
            "title": row["title"],
            "doc_type": row["doc_type"],
            "content": row["content"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def list_documents(self, doc_type: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """List stored documents, optionally filtered by doc_type."""
        with self._connect() as conn:
            if doc_type:
                rows = conn.execute(
                    """
                    SELECT doc_id, title, doc_type, length(content) AS char_count, metadata_json, created_at
                    FROM documents WHERE doc_type = ? ORDER BY created_at DESC LIMIT ?
                    """,
                    (doc_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT doc_id, title, doc_type, length(content) AS char_count, metadata_json, created_at
                    FROM documents ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "doc_type": r["doc_type"],
                "char_count": r["char_count"],
                "metadata": json.loads(r["metadata_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def search_chunks(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Rank chunks using TF-IDF cosine-like overlap against the query."""
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.chunk_index, c.content, c.tokens_json,
                       d.title, d.doc_type
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                """
            ).fetchall()

        if not rows:
            return []

        total_docs = len(rows)
        df: Counter[str] = Counter()
        parsed_rows: list[tuple[sqlite3.Row, Counter[str], int]] = []
        for row in rows:
            tokens = json.loads(row["tokens_json"])
            tf = Counter(tokens)
            for term in tf:
                df[term] += 1
            parsed_rows.append((row, tf, max(len(tokens), 1)))

        scored: list[dict[str, Any]] = []
        q_counts = Counter(query_tokens)
        for row, tf, length in parsed_rows:
            score = 0.0
            for term, q_freq in q_counts.items():
                if term in tf:
                    idf = math.log((1 + total_docs) / (1 + df[term])) + 1.0
                    score += (tf[term] / length) * idf * q_freq
            if score > 0:
                scored.append(
                    {
                        "chunk_id": row["chunk_id"],
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "doc_type": row["doc_type"],
                        "chunk_index": row["chunk_index"],
                        "score": round(score, 4),
                        "content": row["content"],
                    }
                )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def log_audit(
        self,
        thread_id: str,
        stage: str,
        status: str,
        doc_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> str:
        """Record a pipeline audit event."""
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_audit (audit_id, thread_id, doc_id, stage, status, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (audit_id, thread_id, doc_id, stage, status, json.dumps(details or {}), _utc_now()),
            )
        return audit_id


def seed_default_knowledge_base(store: DocumentStore) -> None:
    """Seed sample policy and architecture documents if the store is empty."""
    if store.list_documents(limit=1):
        return
    samples = [
        (
            "kb_rag_arch",
            "RAG & Multi-Agent Architecture Standard",
            "policy",
            (
                "Retrieval-Augmented Generation (RAG) combines document indexing, semantic/keyword "
                "retrieval, and grounded LLM generation. In a production multi-agent document platform, "
                "LangGraph orchestrates stateful workflows, MCP servers expose tools and data sources "
                "such as SQLite/PostgreSQL and local files, and A2A connects independently deployed "
                "validation and report-writing agents."
            ),
        ),
        (
            "kb_compliance_policy",
            "Document Compliance & Validation Policy",
            "compliance",
            (
                "All processed contracts, invoices, and technical reports must include: "
                "1) Document type classification, 2) Extracted monetary amounts, dates, and entities, "
                "3) Grounded citations to source sections, and 4) Zero fabricated figures. "
                "Invoices exceeding $10,000 require secondary compliance review."
            ),
        ),
    ]
    for doc_id, title, doc_type, content in samples:
        store.ingest_document(title=title, content=content, doc_type=doc_type, doc_id=doc_id)
