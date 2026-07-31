"""Public orchestrator API."""

from __future__ import annotations

import uuid

from fastapi import Depends, FastAPI

from app.baseline.monolith import BaselineRuntime
from app.orchestrator.a2a_client import A2AClient
from app.orchestrator.benchmark import run_a2a_benchmark, run_baseline_benchmark
from app.orchestrator.card_registry import load_full_cards
from app.orchestrator.router import route_query
from app.orchestrator.synthesis import synthesize_answer
from app.shared.auth import create_user_token, require_user
from app.shared.metrics import safe_mean
from app.shared.schemas import (
    BenchmarkRunRequest,
    OrchestrateRequest,
    OrchestrateResponse,
    TaskEnvelope,
    TokenRequest,
)
from app.shared.utils import model_to_dict


app = FastAPI(title="orchestrator-api")
cards = load_full_cards()
a2a_client = A2AClient()
baseline = BaselineRuntime()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "orchestrator"}


@app.post("/auth/token")
async def auth_token(request: TokenRequest) -> dict:
    return {"access_token": create_user_token(request.username, request.scopes), "token_type": "bearer"}


@app.post("/orchestrate")
async def orchestrate(
    request: OrchestrateRequest,
    _user=Depends(require_user),
) -> dict:
    if request.mode == "baseline":
        result = await baseline.answer(request.query, request.conversation_id)
        return model_to_dict(result)

    selected_ids = route_query(request.query)
    envelope = TaskEnvelope(
        task_id=str(uuid.uuid4()),
        conversation_id=request.conversation_id,
        user_query=request.query,
        task_type="query",
        context={"route": selected_ids, "mode": "a2a"},
        caller="orchestrator",
        memory_snippets=[],
    )
    results = await a2a_client.invoke_many([cards[agent_id] for agent_id in selected_ids], envelope)
    answer = await synthesize_answer(request.query, results)
    token_usage = {
        "estimated_total_tokens": sum(sum(result.token_usage.values()) for result in results)
    }
    response = OrchestrateResponse(
        mode="a2a",
        answer=answer,
        agent_results=results,
        token_usage=token_usage,
        latency_ms=sum(result.latency_ms for result in results),
    )
    return model_to_dict(response)


@app.post("/benchmark/run")
async def benchmark_run(
    request: BenchmarkRunRequest,
    _user=Depends(require_user),
) -> dict:
    payload: dict = {}
    if request.mode in {"a2a", "both"}:
        payload["a2a"] = model_to_dict(await run_a2a_benchmark(cards, request.question_file))
    if request.mode in {"baseline", "both"}:
        payload["baseline"] = model_to_dict(await run_baseline_benchmark(request.question_file))
    if "a2a" in payload and "baseline" in payload:
        payload["comparison"] = {
            "average_accuracy_gap": payload["a2a"]["average_accuracy"] - payload["baseline"]["average_accuracy"],
            "average_latency_gap_ms": payload["a2a"]["average_latency_ms"] - payload["baseline"]["average_latency_ms"],
            "average_token_gap": payload["a2a"]["average_tokens"] - payload["baseline"]["average_tokens"],
        }
    return payload
