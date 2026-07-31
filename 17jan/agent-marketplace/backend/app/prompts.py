"""Prompt builders for direct agents and the A2A system."""

from __future__ import annotations

import json
from typing import Iterable


def render_schema(schema: dict[str, list[dict[str, str]]]) -> str:
    lines: list[str] = []
    for table, columns in schema.items():
        column_text = ", ".join(f"{col['name']}:{col['type']}" for col in columns)
        lines.append(f"- {table}: {column_text}")
    return "\n".join(lines)


def build_sql_generation_prompt(
    *,
    persona: str,
    knowledge_rules: Iterable[str],
    allowed_tables: Iterable[str],
    user_query: str,
    schema_text: str,
    memory_snippets: list[str],
    context: dict,
) -> str:
    return f"""
You are {persona}.

Business rules:
{chr(10).join(f"- {rule}" for rule in knowledge_rules)}

Allowed tables:
{", ".join(allowed_tables)}

Memory:
{json.dumps(memory_snippets, ensure_ascii=True)}

Context:
{json.dumps(context, ensure_ascii=True)}

Schema:
{schema_text}

Return JSON with keys:
- task_type: one of sales, catalog, mixed, off_topic
- sql: SQL string or empty string if no SQL needed
- answer_plan: short plan
- memory_update: short memory snippet or empty string
- refusal: refusal text or empty string

User question:
{user_query}
""".strip()


def build_answer_prompt(
    *,
    persona: str,
    user_query: str,
    sql: str,
    rows: list[dict],
    answer_plan: str,
) -> str:
    return f"""
You are {persona}.

Write a concise final answer for the user.

Question:
{user_query}

SQL used:
{sql}

Plan:
{answer_plan}

Rows:
{json.dumps(rows, ensure_ascii=True)}
""".strip()


def build_synthesis_prompt(user_query: str, agent_answers: list[dict]) -> str:
    return f"""
You are an orchestrator synthesizing multiple agent outputs into one answer.

User question:
{user_query}

Agent answers:
{json.dumps(agent_answers, ensure_ascii=True)}

Write one final response that merges the useful parts without mentioning internal architecture.
""".strip()
