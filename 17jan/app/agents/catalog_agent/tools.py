"""Catalog agent tools."""

from __future__ import annotations

from app.shared.db import execute_sql, get_schema, list_tables
from app.shared.memory import MemoryStore


memory_store = MemoryStore()


def load_memory(conversation_id: str) -> list[str]:
    return memory_store.load(conversation_id, "catalog_agent")


def save_memory(conversation_id: str, snippet: str) -> None:
    memory_store.save(conversation_id, "catalog_agent", snippet)


def get_business_rules() -> list[str]:
    from app.agents.catalog_agent.knowledge import BUSINESS_RULES

    return BUSINESS_RULES


TOOLS = {
    "list_tables": list_tables,
    "get_schema": get_schema,
    "execute_sql": execute_sql,
    "load_memory": load_memory,
    "save_memory": save_memory,
    "get_business_rules": get_business_rules,
}
