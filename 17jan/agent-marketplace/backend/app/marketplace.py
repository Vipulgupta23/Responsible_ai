"""Marketplace registry and agent metadata builders."""

from __future__ import annotations

from app.agents import get_agent_by_id, get_agents, is_direct_agent
from app.config import settings
from app.private_agents import PRIVATE_AGENT_META, redact_card
from app.runner import build_run_api_examples


def build_direct_agent_summary(agent: dict, base_url: str) -> dict:
    return {
        "id": agent["id"],
        "name": agent["name"],
        "description": agent["description"],
        "inputPlaceholder": agent["input_placeholder"],
        "outputMode": agent["output_mode"],
        "exampleInput": agent["example_input"],
        "apiPath": f"/agent/{agent['id']}/run",
        "accessMode": "direct",
        "requiresAuth": True,
        "benchmarkEligible": False,
        "targetAgentId": None,
        "agentCard": {
            "id": agent["id"],
            "visibility": "public",
            "persona": agent["card"]["persona"],
            "strengths": agent["card"]["strengths"],
            "bestFor": agent["card"]["best_for"],
            "systemPrompt": agent["system_prompt"],
            "outputMode": agent["output_mode"],
            "url": f"{base_url}/agent/{agent['id']}",
            "auth": {
                "scheme": "bearer-jwt",
                "issuer": settings.jwt_issuer,
                "audience": settings.orchestrator_audience,
                "requiredScopes": ["run:agent"],
            },
            "capabilities": agent["card"]["capabilities"],
            "tools": agent["card"]["tools"],
            "apiPath": f"/agent/{agent['id']}/run",
            "accessMode": "direct",
            "apiExamples": build_run_api_examples(base_url, agent["id"], agent["example_input"]),
        },
    }


def build_private_agent_summary(agent_id: str, card, base_url: str) -> dict:
    meta = PRIVATE_AGENT_META[agent_id]
    public_card = redact_card(card)
    public_card["systemPrompt"] = (
        "This specialist agent builds SQL and final answers dynamically from its persona, "
        "context, memory, knowledge scope, and tool outputs."
    )
    public_card["accessMode"] = "orchestrated"
    public_card["apiPath"] = f"/agent/{agent_id}/run"
    public_card["apiExamples"] = build_run_api_examples(base_url, agent_id, meta["example_input"])
    return {
        "id": agent_id,
        "name": card.name,
        "description": card.description,
        "inputPlaceholder": meta["input_placeholder"],
        "outputMode": meta["output_mode"],
        "exampleInput": meta["example_input"],
        "apiPath": f"/agent/{agent_id}/run",
        "accessMode": "orchestrated",
        "requiresAuth": True,
        "benchmarkEligible": True,
        "targetAgentId": agent_id,
        "agentCard": public_card,
    }


def build_marketplace_payload(base_url: str, private_cards: dict) -> dict:
    agents = [build_direct_agent_summary(agent, base_url) for agent in get_agents()]
    agents.extend(
        build_private_agent_summary(agent_id, card, base_url)
        for agent_id, card in private_cards.items()
    )
    return {
        "marketplace": {
            "name": "Hybrid Agent Marketplace",
            "description": "Browse public direct agents and protected private A2A specialists from one Python platform.",
            "usage": "Use /auth/token for a demo bearer token, then call /agent/:id/run or /orchestrate.",
            "orchestrator": {
                "path": "/orchestrate",
                "mode": "a2a-or-baseline",
                "requiresAuth": True,
            },
            "benchmark": {
                "path": "/benchmark/run",
                "requiresAuth": True,
            },
        },
        "agents": agents,
    }


def get_public_agent_metadata(agent_id: str, base_url: str, private_cards: dict) -> dict | None:
    if is_direct_agent(agent_id):
        agent = get_agent_by_id(agent_id)
        return build_direct_agent_summary(agent, base_url) if agent else None
    if agent_id in private_cards:
        return build_private_agent_summary(agent_id, private_cards[agent_id], base_url)
    return None
