"""FastAPI backend application."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.auth import (
    create_user_token,
    require_scope,
    require_service_token,
    require_user,
)
from app.benchmark import run_a2a_benchmark, run_baseline_benchmark
from app.config import settings
from app.marketplace import build_marketplace_payload, get_public_agent_metadata
from app.orchestrator import OrchestratorService
from app.private_agents import build_private_runtimes, load_private_cards
from app.runner import AgentNotFoundError, run_public_agent
from app.schemas import (
    AgentRunRequest,
    BenchmarkRunRequest,
    OrchestrateRequest,
    TaskEnvelope,
    TokenRequest,
    TokenResponse,
)
from app.utils import model_to_dict


def get_base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield


private_cards = load_private_cards()
private_runtimes = build_private_runtimes()
orchestrator = OrchestratorService(private_cards=private_cards, private_runtimes=private_runtimes)

app = FastAPI(title="Agent Marketplace Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.cors_origin, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AgentNotFoundError)
async def handle_agent_not_found(_: Request, exc: AgentNotFoundError):
    return JSONResponse(
        status_code=404,
        content={"error": {"message": str(exc), "details": None, "statusCode": 404}},
    )


@app.exception_handler(HTTPException)
async def handle_http_exception(_: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": str(exc.detail),
                "details": None,
                "statusCode": exc.status_code,
            }
        },
    )


@app.exception_handler(RuntimeError)
async def handle_runtime_error(_: Request, exc: RuntimeError):
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "message": str(exc),
                "details": None,
                "statusCode": 502,
            }
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "agent-marketplace"}


@app.post("/auth/token", response_model=TokenResponse)
async def auth_token(request: TokenRequest) -> dict:
    return {"access_token": create_user_token(request.username, request.scopes), "token_type": "bearer"}


@app.get("/marketplace/agents")
async def list_marketplace_agents(request: Request):
    return build_marketplace_payload(get_base_url(request), private_cards)


@app.get("/marketplace/orchestrator")
async def get_orchestrator_card(request: Request):
    base_url = get_base_url(request)
    return {
        "id": "northwind-orchestrator",
        "name": "Northwind Orchestrator",
        "description": "Routes user questions to one or both private specialists, then compares A2A vs baseline.",
        "path": f"{base_url}/orchestrate",
        "benchmarkPath": f"{base_url}/benchmark/run",
        "requiresAuth": True,
        "capabilities": ["a2a-routing", "baseline-comparison", "benchmarking"],
    }


@app.get("/agents")
async def list_agents(request: Request):
    payload = build_marketplace_payload(get_base_url(request), private_cards)
    return {"agents": payload["agents"]}


@app.get("/agent/{agent_id}")
async def get_agent(agent_id: str, request: Request):
    payload = get_public_agent_metadata(agent_id, get_base_url(request), private_cards)
    if payload is None:
        raise AgentNotFoundError("Agent not found")
    return payload


@app.post("/agent/{agent_id}/run")
async def execute_agent(
    agent_id: str,
    body: AgentRunRequest,
    request: Request,
    _user=Depends(require_scope("run:agent")),
):
    if not body.input.strip():
        raise HTTPException(status_code=400, detail="Input is required")
    return await run_public_agent(agent_id, body.input.strip(), get_base_url(request), orchestrator)


@app.post("/orchestrate")
async def orchestrate(
    request: OrchestrateRequest,
    _user=Depends(require_scope("orchestrate")),
):
    return model_to_dict(
        await orchestrator.orchestrate(
            query=request.query,
            conversation_id=request.conversation_id,
            mode=request.mode,
            target_agent_id=request.target_agent_id,
        )
    )


@app.post("/benchmark/run")
async def benchmark_run(
    request: BenchmarkRunRequest,
    _user=Depends(require_scope("benchmark:run")),
):
    payload: dict = {}
    if request.mode in {"a2a", "both"}:
        payload["a2a"] = model_to_dict(await run_a2a_benchmark(orchestrator, request.question_file))
    if request.mode in {"baseline", "both"}:
        payload["baseline"] = model_to_dict(await run_baseline_benchmark(orchestrator, request.question_file))
    if "a2a" in payload and "baseline" in payload:
        payload["comparison"] = {
            "average_accuracy_gap": payload["a2a"]["average_accuracy"] - payload["baseline"]["average_accuracy"],
            "average_latency_gap_ms": payload["a2a"]["average_latency_ms"] - payload["baseline"]["average_latency_ms"],
            "average_token_gap": payload["a2a"]["average_tokens"] - payload["baseline"]["average_tokens"],
        }
    return payload


@app.get("/internal/agents/{agent_id}/card")
async def get_internal_card(
    agent_id: str,
    authorization: str | None = Header(default=None),
):
    card = private_cards.get(agent_id)
    if not card:
        raise AgentNotFoundError("Agent not found")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    require_service_token(authorization.split(" ", 1)[1], audience=card.auth.audience)
    return model_to_dict(card)


@app.post("/internal/agents/{agent_id}/tasks")
async def run_internal_task(
    agent_id: str,
    envelope: TaskEnvelope,
    authorization: str | None = Header(default=None),
):
    runtime = private_runtimes.get(agent_id)
    card = private_cards.get(agent_id)
    if not runtime or not card:
        raise AgentNotFoundError("Agent not found")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    require_service_token(authorization.split(" ", 1)[1], audience=card.auth.audience)
    result = await runtime.run_task(envelope)
    return model_to_dict(result)


@app.get("/me")
async def me(payload=Depends(require_user)):
    return {"user": payload["sub"], "scope": payload.get("scope", [])}
