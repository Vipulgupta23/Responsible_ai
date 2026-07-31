"""Orchestrator, routing, and baseline runtime."""

from __future__ import annotations

import json
import uuid

from app.db import execute_sql, get_schema
from app.llm import OllamaClient
from app.metrics import estimate_tokens_from_text, timer
from app.private_agents import PRIVATE_AGENT_META
from app.prompts import build_answer_prompt, build_sql_generation_prompt, build_synthesis_prompt, render_schema
from app.schemas import OrchestrateResponse, TaskEnvelope, TaskResult


SALES_KEYWORDS = {
    "customer",
    "customers",
    "order",
    "orders",
    "revenue",
    "sales",
    "ship",
    "shipping",
    "employee",
    "employees",
    "region",
    "territory",
}

CATALOG_KEYWORDS = {
    "product",
    "products",
    "supplier",
    "suppliers",
    "category",
    "categories",
    "stock",
    "inventory",
    "price",
    "pricing",
}


def route_query(query: str, target_agent_id: str | None = None) -> list[str]:
    if target_agent_id:
        return [target_agent_id]

    lowered = query.lower()
    wants_sales = any(keyword in lowered for keyword in SALES_KEYWORDS)
    wants_catalog = any(keyword in lowered for keyword in CATALOG_KEYWORDS)

    if wants_sales and wants_catalog:
        return ["sales_agent", "catalog_agent"]
    if wants_catalog:
        return ["catalog_agent"]
    return ["sales_agent"]


class BaselineRuntime:
    def __init__(self) -> None:
        self.llm = OllamaClient()
        self.allowed_tables = list(
            dict.fromkeys(
                PRIVATE_AGENT_META["sales_agent"]["allowed_tables"]
                + PRIVATE_AGENT_META["catalog_agent"]["allowed_tables"]
            )
        )
        self.rules = (
            PRIVATE_AGENT_META["sales_agent"]["rules"]
            + PRIVATE_AGENT_META["catalog_agent"]["rules"]
        )

    async def answer(self, query: str, conversation_id: str) -> OrchestrateResponse:
        with timer() as total_ms:
            try:
                schema = get_schema(self.allowed_tables)
            except FileNotFoundError:
                schema = {table: [] for table in self.allowed_tables}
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
            token_usage["answer_prompt_tokens"] = estimate_tokens_from_text(answer_prompt)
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


class OrchestratorService:
    def __init__(self, private_cards: dict, private_runtimes: dict) -> None:
        self.private_cards = private_cards
        self.private_runtimes = private_runtimes
        self.baseline = BaselineRuntime()
        self.llm = OllamaClient()

    def get_public_agent_name(self, agent_id: str) -> str:
        return self.private_cards[agent_id].name

    def get_public_agent_example(self, agent_id: str) -> str:
        return PRIVATE_AGENT_META[agent_id]["example_input"]

    async def invoke_agent(self, agent_id: str, envelope: TaskEnvelope) -> TaskResult:
        runtime = self.private_runtimes[agent_id]
        return await runtime.run_task(envelope)

    async def synthesize_answer(self, user_query: str, results: list[TaskResult]) -> str:
        if len(results) == 1:
            return results[0].answer

        prompt = build_synthesis_prompt(
            user_query,
            [
                {
                    "agent_id": result.agent_id,
                    "answer": result.answer,
                    "status": result.status,
                }
                for result in results
            ],
        )
        try:
            return await self.llm.chat_text(prompt)
        except Exception:
            return "\n\n".join(result.answer for result in results if result.answer)

    async def orchestrate(
        self,
        *,
        query: str,
        conversation_id: str,
        mode: str = "a2a",
        target_agent_id: str | None = None,
    ) -> OrchestrateResponse:
        if mode == "baseline":
            return await self.baseline.answer(query, conversation_id)

        selected_ids = route_query(query, target_agent_id=target_agent_id)
        envelope = TaskEnvelope(
            task_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            user_query=query,
            task_type="query",
            context={"route": selected_ids, "mode": "a2a"},
            caller="orchestrator",
            memory_snippets=[],
        )

        results = [await self.invoke_agent(agent_id, envelope) for agent_id in selected_ids]
        answer = await self.synthesize_answer(query, results)
        token_usage = {
            "estimated_total_tokens": sum(sum(result.token_usage.values()) for result in results)
        }
        return OrchestrateResponse(
            mode="a2a",
            answer=answer,
            agent_results=results,
            token_usage=token_usage,
            latency_ms=sum(result.latency_ms for result in results),
        )
