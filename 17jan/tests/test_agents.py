import pytest

from app.agents.sales_agent.main import runtime as sales_runtime
from app.shared.schemas import TaskEnvelope


@pytest.mark.asyncio
async def test_sales_agent_runtime(monkeypatch):
    async def fake_json(_prompt):
        return {
            "task_type": "sales",
            "sql": "",
            "answer_plan": "No SQL needed",
            "memory_update": "User asked about sales.",
            "refusal": "I cannot answer without the Northwind database yet.",
        }

    monkeypatch.setattr(sales_runtime.llm, "chat_json", fake_json)
    envelope = TaskEnvelope(
        task_id="1",
        conversation_id="test",
        user_query="What is the revenue?",
        task_type="query",
        context={},
        memory_snippets=[],
        caller="orchestrator",
    )
    result = await sales_runtime.run_task(envelope)
    assert result.agent_id == "sales_agent"
    assert result.status == "ok"
