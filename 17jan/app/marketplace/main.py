"""Public marketplace API."""

from fastapi import FastAPI

from app.marketplace.registry import get_registry_payload


app = FastAPI(title="marketplace-api")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "marketplace"}


@app.get("/marketplace/agents")
async def marketplace_agents() -> dict:
    return get_registry_payload()


@app.get("/marketplace/orchestrator")
async def marketplace_orchestrator() -> dict:
    payload = get_registry_payload()
    return payload["marketplace"]
