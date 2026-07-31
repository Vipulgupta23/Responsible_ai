"""Reusable agent runtime and FastAPI factory."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.shared.auth import decode_token
from app.shared.db import get_schema, list_tables, execute_sql
from app.shared.llm import OllamaClient
from app.shared.metrics import estimate_tokens_from_text, timer
from app.shared.prompts import (
    build_answer_prompt,
    build_sql_generation_prompt,
    render_schema,
)
from app.shared.schemas import AgentCard, TaskEnvelope, TaskResult
from app.shared.utils import model_to_dict, validate_model


class AgentRuntime:
    def __init__(
        self,
        *,
        card_path: str,
        agent_id: str,
        persona_name: str,
        persona_role: str,
        persona_style: str,
        rules: list[str],
        allowed_tables: list[str],
        load_memory_fn,
        save_memory_fn,
    ) -> None:
        self.card_path = Path(card_path)
        self.agent_id = agent_id
        self.persona_text = f"{persona_name}, a {persona_role}. Style: {persona_style}"
        self.rules = rules
        self.allowed_tables = allowed_tables
        self.load_memory_fn = load_memory_fn
        self.save_memory_fn = save_memory_fn
        self.llm = OllamaClient()

    def card(self) -> AgentCard:
        return validate_model(AgentCard, json.loads(self.card_path.read_text()))

    async def run_task(self, envelope: TaskEnvelope) -> TaskResult:
        with timer() as total_ms:
            memory_snippets = self.load_memory_fn(envelope.conversation_id)
            tool_trace = []

            try:
                available_tables = [table for table in list_tables() if table in self.allowed_tables]
                tool_trace.append({"tool": "list_tables", "tables": available_tables})
                schema = get_schema(available_tables)
                tool_trace.append({"tool": "get_schema", "tables": available_tables})
            except FileNotFoundError as exc:
                available_tables = list(self.allowed_tables)
                schema = {table: [] for table in available_tables}
                tool_trace.append(
                    {
                        "tool": "db_fallback",
                        "message": str(exc),
                        "tables": available_tables,
                    }
                )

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
                total_ms[0] = total_ms[0]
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
                    self.save_memory_fn(envelope.conversation_id, memory_update)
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
                    answer=(
                        f"{self.agent_id} could not complete its database step. "
                        f"SQL error: {exc}"
                    ),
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
                self.save_memory_fn(envelope.conversation_id, memory_update)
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


def create_agent_app(runtime: AgentRuntime) -> FastAPI:
    card = runtime.card()
    app = FastAPI(title=card.name)
    security = HTTPBearer(auto_error=False)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "agent_id": runtime.agent_id}

    @app.get("/card")
    async def get_card() -> dict:
        return model_to_dict(card)

    def _require_agent_service(
        credentials: HTTPAuthorizationCredentials = Depends(security),
    ) -> dict:
        if not credentials:
            raise RuntimeError("Missing bearer token")
        return decode_token(credentials.credentials, audience=card.auth.audience)

    @app.post("/tasks")
    async def run_task(
        envelope: TaskEnvelope,
        _payload=Depends(_require_agent_service),
    ) -> dict:
        result = await runtime.run_task(envelope)
        return model_to_dict(result)

    return app
