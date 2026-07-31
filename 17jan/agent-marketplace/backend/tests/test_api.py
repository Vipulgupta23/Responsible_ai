from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.auth import create_service_token
from app.main import app, orchestrator


client = TestClient(app)


def get_user_headers(scopes=None):
    response = client.post(
        "/auth/token",
        json={"username": "demo", "scopes": scopes or ["run:agent", "orchestrate", "benchmark:run"]},
    )
    assert response.status_code == 200
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_lists_marketplace_agents():
    response = client.get("/marketplace/agents")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["agents"]) >= 5
    assert any(agent["accessMode"] == "orchestrated" for agent in payload["agents"])


def test_get_single_private_agent_card_is_redacted():
    response = client.get("/agent/sales_agent")
    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "sales_agent"
    assert payload["agentCard"]["url"] == "internal://hidden"


def test_direct_agent_run_requires_auth():
    response = client.post("/agent/code-assistant/run", json={"input": "Write a helper"})
    assert response.status_code == 401


def test_direct_agent_run_with_auth(monkeypatch):
    async def fake_chat_text(self, prompt):
        return "```python\nprint('ok')\n```"

    monkeypatch.setattr("app.runner.OllamaClient.chat_text", fake_chat_text)

    response = client.post(
        "/agent/code-assistant/run",
        headers=get_user_headers(["run:agent"]),
        json={"input": "Write a helper"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["accessMode"] == "direct"
    assert "print('ok')" in payload["output"]


def test_orchestrated_agent_run_with_auth(monkeypatch):
    async def fake_orchestrate(*, query, conversation_id, mode="a2a", target_agent_id=None):
        return orchestrator.baseline.answer.__annotations__  # pragma: no cover

    monkeypatch.setattr(
        orchestrator,
        "orchestrate",
        lambda **kwargs: _fake_orchestrate_response(),
    )

    response = client.post(
        "/agent/sales_agent/run",
        headers=get_user_headers(["run:agent"]),
        json={"input": "Which customer placed the most orders?"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["accessMode"] == "orchestrated"
    assert payload["agentId"] == "sales_agent"


async def _fake_orchestrate_response():
    from app.schemas import OrchestrateResponse, TaskResult

    result = TaskResult(
        task_id="1",
        agent_id="sales_agent",
        status="ok",
        answer="The top customer is QUICK-Stop.",
        latency_ms=10,
        token_usage={"estimated_total_tokens": 42},
    )
    return OrchestrateResponse(
        mode="a2a",
        answer="The top customer is QUICK-Stop.",
        agent_results=[result],
        token_usage={"estimated_total_tokens": 42},
        latency_ms=10,
    )


def test_benchmark_requires_auth():
    response = client.post("/benchmark/run", json={"mode": "both"})
    assert response.status_code == 401


def test_benchmark_with_auth(monkeypatch):
    from app.schemas import BenchmarkSummary

    async def fake_a2a(_orchestrator, _filename):
        return BenchmarkSummary(rows=[], average_accuracy=0.8, average_latency_ms=300, average_tokens=500)

    async def fake_baseline(_orchestrator, _filename):
        return BenchmarkSummary(rows=[], average_accuracy=0.7, average_latency_ms=200, average_tokens=450)

    monkeypatch.setattr("app.main.run_a2a_benchmark", fake_a2a)
    monkeypatch.setattr("app.main.run_baseline_benchmark", fake_baseline)

    response = client.post(
        "/benchmark/run",
        headers=get_user_headers(["benchmark:run"]),
        json={"mode": "both"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["comparison"]["average_accuracy_gap"] == pytest.approx(0.1)


def test_internal_card_requires_service_token():
    response = client.get("/internal/agents/sales_agent/card")
    assert response.status_code == 401

    service_token = create_service_token("sales-agent")
    response = client.get(
        "/internal/agents/sales_agent/card",
        headers={"Authorization": f"Bearer {service_token}"},
    )
    assert response.status_code == 200
    assert response.json()["agent_id"] == "sales_agent"
