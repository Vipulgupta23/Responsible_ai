"""Marketplace registry access."""

from __future__ import annotations

from app.orchestrator.card_registry import load_public_registry
from app.shared.config import settings


def get_registry_payload() -> dict:
    return {
        "marketplace": {
            "name": "Hybrid A2A Marketplace",
            "description": "Public registry for the orchestrator and redacted agent metadata.",
            "usage": "Use the orchestrator endpoint for authenticated access.",
            "orchestrator_url": settings.orchestrator_url,
        },
        "agents": load_public_registry(),
    }
