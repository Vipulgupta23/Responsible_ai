"""Conversation memory persisted in SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.shared.config import settings


class MemoryStore:
    def __init__(self, path: str | None = None) -> None:
        self.path = path or settings.memory_db_path
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def load(self, conversation_id: str, agent_id: str, limit: int = 5) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT snippet
                FROM memory_entries
                WHERE conversation_id = ? AND agent_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, agent_id, limit),
            ).fetchall()
        return [row["snippet"] for row in rows]

    def save(self, conversation_id: str, agent_id: str, snippet: str) -> None:
        if not snippet.strip():
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_entries (conversation_id, agent_id, snippet)
                VALUES (?, ?, ?)
                """,
                (conversation_id, agent_id, snippet.strip()),
            )
