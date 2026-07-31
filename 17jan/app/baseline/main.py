"""Optional baseline API."""

from fastapi import FastAPI

from app.baseline.monolith import BaselineRuntime
from app.shared.schemas import OrchestrateRequest
from app.shared.utils import model_to_dict


app = FastAPI(title="baseline-api")
runtime = BaselineRuntime()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "baseline"}


@app.post("/query")
async def query(request: OrchestrateRequest) -> dict:
    result = await runtime.answer(request.query, request.conversation_id)
    return model_to_dict(result)
