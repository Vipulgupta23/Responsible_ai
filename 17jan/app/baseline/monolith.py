"""Monolithic non-A2A baseline runtime."""

from __future__ import annotations

import json

from app.agents.catalog_agent.knowledge import ALLOWED_TABLES as CATALOG_TABLES, BUSINESS_RULES as CATALOG_RULES
from app.agents.sales_agent.knowledge import ALLOWED_TABLES as SALES_TABLES, BUSINESS_RULES as SALES_RULES
from app.shared.db import execute_sql, get_schema
from app.shared.llm import OllamaClient
from app.shared.metrics import estimate_tokens_from_text, timer
from app.shared.prompts import build_answer_prompt, build_sql_generation_prompt, render_schema
from app.shared.schemas import OrchestrateResponse, TaskResult


class BaselineRuntime:
    def __init__(self) -> None:
        self.llm = OllamaClient()
        self.allowed_tables = list(dict.fromkeys(SALES_TABLES + CATALOG_TABLES))
        self.rules = SALES_RULES + CATALOG_RULES

    async def answer(self, query: str, conversation_id: str) -> OrchestrateResponse:
        with timer() as total_ms:
            schema = get_schema(self.allowed_tables)
            prompt = build_sql_generation_prompt(
                persona="a neutral business analyst that can answer both sales and catalog questions",
                knowledge_rules=self.rules,
                allowed_tables=self.allowed_tables,
                user_query=query,
                schema_text=render_schema(schema),
                memory_snippets=[],
                context={"conversation_id": conversation_id, "mode": "baseline"},
            )
            token_usage = {"prompt_tokens": estimate_tokens_from_text(prompt)}
            plan = await self.llm.chat_json(prompt)
            token_usage["planning_tokens"] = estimate_tokens_from_text(json.dumps(plan))

            refusal = str(plan.get("refusal", "")).strip()
            if refusal:
                result = TaskResult(
                    task_id="baseline-task",
                    agent_id="baseline_monolith",
                    status="ok",
                    answer=refusal,
                    token_usage=token_usage,
                    latency_ms=total_ms[0],
                )
                return OrchestrateResponse(
                    mode="baseline",
                    answer=refusal,
                    agent_results=[result],
                    token_usage=token_usage,
                    latency_ms=total_ms[0],
                )

            sql = str(plan.get("sql", "")).strip()
            rows = execute_sql(sql) if sql else []
            answer_prompt = build_answer_prompt(
                persona="a neutral business analyst",
                user_query=query,
                sql=sql,
                rows=rows,
                answer_plan=str(plan.get("answer_plan", "")).strip(),
            )
            answer = await self.llm.chat_text(answer_prompt)
            token_usage["answer_tokens"] = estimate_tokens_from_text(answer)
            result = TaskResult(
                task_id="baseline-task",
                agent_id="baseline_monolith",
                status="ok",
                answer=answer,
                structured_data={"sql": sql, "rows": rows},
                token_usage=token_usage,
                latency_ms=total_ms[0],
            )
            return OrchestrateResponse(
                mode="baseline",
                answer=answer,
                agent_results=[result],
                token_usage=token_usage,
                latency_ms=total_ms[0],
            )
