"""SQLite helpers for Northwind access."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from app.config import settings


def _quote_identifier(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def normalize_sql(query: str) -> str:
    replacements = {
        r"\bOrders Details\b": '"Order Details"',
        r"\bOrder Details\b": '"Order Details"',
    }
    normalized = query
    for pattern, replacement in replacements.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    return normalized


def db_exists() -> bool:
    return Path(settings.northwind_db_path).exists()


def _connect() -> sqlite3.Connection:
    if not db_exists():
        raise FileNotFoundError(
            f"Northwind database not found at {settings.northwind_db_path}. "
            "Set NORTHWIND_DB_PATH or copy the DB into place."
        )
    conn = sqlite3.connect(settings.northwind_db_path)
    conn.row_factory = sqlite3.Row
    return conn


def list_tables() -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    return [row["name"] for row in rows]


def get_schema(table_names: list[str]) -> dict[str, list[dict[str, str]]]:
    schema: dict[str, list[dict[str, str]]] = {}
    with _connect() as conn:
        for table in table_names:
            rows = conn.execute(f"PRAGMA table_info({_quote_identifier(table)})").fetchall()
            schema[table] = [
                {"name": row["name"], "type": row["type"] or "TEXT"} for row in rows
            ]
    return schema


def execute_sql(query: str, limit: int = 25) -> list[dict[str, str]]:
    with _connect() as conn:
        rows = conn.execute(normalize_sql(query)).fetchmany(limit)
    return [dict(row) for row in rows]
