"""Private A2A agent definitions, card loading, and runtime execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.config import CARDS_DIR, settings
from app.db import execute_sql, get_schema, list_tables
from app.llm import OllamaClient
from app.memory import MemoryStore
from app.metrics import estimate_tokens_from_text, timer
from app.prompts import build_answer_prompt, build_sql_generation_prompt, render_schema
from app.schemas import A2AAgentCard, TaskEnvelope, TaskResult
from app.utils import model_to_dict, validate_model


PRIVATE_AGENT_META = {
    "sales_agent": {
        "public_id": "sales_agent",
        "card_filename": "sales_agent.card.json",
        "allowed_tables": [
            "Customers",
            "Orders",
            "Order Details",
            "Employees",
            "Shippers",
            "Territories",
            "Region",
        ],
        "rules": [
            "Use Northwind-style joins between Orders and Order Details for sales totals.",
            "Prefer SUM(UnitPrice * Quantity * (1 - Discount)) for revenue calculations.",
            "Keep answers focused on customers, orders, employees, shippers, regions, and territories.",
        ],
        "persona_name": "Ava",
        "persona_role": "Sales analyst",
        "persona_style": "Concise, KPI-focused, business-friendly, and clear about numbers.",
        "input_placeholder": "Ask about revenue, customers, orders, regions, or shipping...",
        "example_input": "Which customer placed the most orders?",
        "output_mode": "analysis",
    },
    "catalog_agent": {
        "public_id": "catalog_agent",
        "card_filename": "catalog_agent.card.json",
        "allowed_tables": [
            "Products",
            "Suppliers",
            "Categories",
            "Order Details",
        ],
        "rules": [
            "Keep answers focused on products, suppliers, categories, pricing, and stock levels.",
            "For best-selling products use Order Details aggregated by ProductID.",
            "When the question is outside catalog scope, say so instead of guessing.",
        ],
        "persona_name": "Noah",
        "persona_role": "Catalog operations specialist",
        "persona_style": "Operational, inventory-aware, supplier-aware, and practical.",
        "input_placeholder": "Ask about products, suppliers, categories, pricing, or stock...",
        "example_input": "Which supplier provides the most products?",
        "output_mode": "analysis",
    },
}


def _card_path(filename: str) -> Path:
    return Path(CARDS_DIR) / filename


def load_private_card(agent_id: str) -> A2AAgentCard:
    meta = PRIVATE_AGENT_META[agent_id]
    card = validate_model(A2AAgentCard, json.loads(_card_path(meta["card_filename"]).read_text()))
    card.url = f"{settings.internal_base_url}/internal/agents/{agent_id}"
    return card


def load_private_cards() -> dict[str, A2AAgentCard]:
    return {agent_id: load_private_card(agent_id) for agent_id in PRIVATE_AGENT_META}


def redact_card(card: A2AAgentCard) -> dict:
    payload = model_to_dict(card)
    payload["url"] = "internal://hidden"
    payload["visibility"] = "public"
    return payload


@dataclass
class PrivateAgentRuntime:
    agent_id: str
    persona_name: str
    persona_role: str
    persona_style: str
    rules: list[str]
    allowed_tables: list[str]
    memory_store: MemoryStore

    def __post_init__(self) -> None:
        self.llm = OllamaClient()
        self.persona_text = (
            f"{self.persona_name}, a {self.persona_role}. Style: {self.persona_style}"
        )

    def load_memory(self, conversation_id: str) -> list[str]:
        return self.memory_store.load(conversation_id, self.agent_id)

    def save_memory(self, conversation_id: str, snippet: str) -> None:
        self.memory_store.save(conversation_id, self.agent_id, snippet)

    async def run_task(self, envelope: TaskEnvelope) -> TaskResult:
        with timer() as total_ms:
            memory_snippets = self.load_memory(envelope.conversation_id)
            tool_trace = []

            try:
                available_tables = [table for table in list_tables() if table in self.allowed_tables]
                tool_trace.append({"tool": "list_tables", "tables": available_tables})
                schema = get_schema(available_tables)
                tool_trace.append({"tool": "get_schema", "tables": available_tables})
            except FileNotFoundError as exc:
                available_tables = list(self.allowed_tables)
                schema = {table: [] for table in available_tables}
                tool_trace.append({"tool": "db_fallback", "message": str(exc), "tables": available_tables})

            prompt = build_sql_generation_prompt(
                persona=self.persona_text,
                knowledge_rules=self.rules,
                allowed_tables=available_tables,
                user_query=envelope.user_query,
                schema_text=render_schema(schema),
                memory_snippets=memory_snippets + envelope.memory_snippets,
                context=envelope.context,
            )

            token_usage = {"prompt_tokens": estimate_tokens_from_text(prompt)}

            try:
                plan = await self.llm.chat_json(prompt)
            except Exception as exc:
                return TaskResult(
                    task_id=envelope.task_id,
                    agent_id=self.agent_id,
                    status="error",
                    answer=f"{self.agent_id} could not parse an Ollama response.",
                    error=str(exc),
                    latency_ms=total_ms[0],
                    token_usage=token_usage,
                    tool_trace=tool_trace,
                )

            raw_plan_text = json.dumps(plan, ensure_ascii=True)
            token_usage["planning_tokens"] = estimate_tokens_from_text(raw_plan_text)

            refusal = str(plan.get("refusal", "")).strip()
            sql = str(plan.get("sql", "")).strip()
            answer_plan = str(plan.get("answer_plan", "")).strip()
            memory_update = str(plan.get("memory_update", "")).strip()

            if refusal:
                if memory_update:
                    self.save_memory(envelope.conversation_id, memory_update)
                    tool_trace.append({"tool": "save_memory", "snippet": memory_update})
                return TaskResult(
                    task_id=envelope.task_id,
                    agent_id=self.agent_id,
                    status="ok",
                    answer=refusal,
                    latency_ms=total_ms[0],
                    token_usage=token_usage,
                    tool_trace=tool_trace,
                    citations=[self.agent_id],
                )

            try:
                rows = execute_sql(sql) if sql else []
                if sql:
                    tool_trace.append({"tool": "execute_sql", "query": sql, "row_count": len(rows)})
            except Exception as exc:
                tool_trace.append({"tool": "execute_sql", "query": sql, "error": str(exc)})
                return TaskResult(
                    task_id=envelope.task_id,
                    agent_id=self.agent_id,
                    status="error",
                    answer=f"{self.agent_id} could not complete its database step. SQL error: {exc}",
                    structured_data={"sql": sql},
                    tool_trace=tool_trace,
                    citations=[self.agent_id],
                    token_usage=token_usage,
                    latency_ms=total_ms[0],
                    error=str(exc),
                )

            answer_prompt = build_answer_prompt(
                persona=self.persona_text,
                user_query=envelope.user_query,
                sql=sql,
                rows=rows,
                answer_plan=answer_plan,
            )
            token_usage["answer_prompt_tokens"] = estimate_tokens_from_text(answer_prompt)
            answer = await self.llm.chat_text(answer_prompt)
            token_usage["answer_tokens"] = estimate_tokens_from_text(answer)

            if memory_update:
                self.save_memory(envelope.conversation_id, memory_update)
                tool_trace.append({"tool": "save_memory", "snippet": memory_update})

            return TaskResult(
                task_id=envelope.task_id,
                agent_id=self.agent_id,
                status="ok",
                answer=answer,
                structured_data={"sql": sql, "rows": rows},
                tool_trace=tool_trace,
                citations=[self.agent_id],
                token_usage=token_usage,
                latency_ms=total_ms[0],
            )


def build_private_runtimes() -> dict[str, PrivateAgentRuntime]:
    store = MemoryStore()
    return {
        agent_id: PrivateAgentRuntime(
            agent_id=agent_id,
            persona_name=meta["persona_name"],
            persona_role=meta["persona_role"],
            persona_style=meta["persona_style"],
            rules=meta["rules"],
            allowed_tables=meta["allowed_tables"],
            memory_store=store,
        )
        for agent_id, meta in PRIVATE_AGENT_META.items()
    }
