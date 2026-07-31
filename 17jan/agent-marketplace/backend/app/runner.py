"""Reusable execution pipeline for public direct agents and orchestrated private agents."""

from __future__ import annotations

import time

from app.agents import get_agent_by_id, is_direct_agent
from app.config import settings
from app.llm import OllamaClient
from app.orchestrator import OrchestratorService
from app.utils import model_to_dict, normalize_output


class AgentNotFoundError(Exception):
    pass


def build_run_api_examples(base_url: str, agent_id: str, example_input: str) -> dict[str, str]:
    endpoint = f"{base_url}/agent/{agent_id}/run"
    escaped = example_input.replace("\\", "\\\\").replace('"', '\\"')
    return {
        "curl": (
            f"curl -X POST {endpoint} \\\n"
            '  -H "Authorization: Bearer YOUR_TOKEN" \\\n'
            '  -H "Content-Type: application/json" \\\n'
            f'  -d \'{{"input":"{escaped}"}}\''
        ),
        "fetch": (
            f'fetch("{endpoint}", {{\n'
            '  method: "POST",\n'
            '  headers: {\n'
            '    "Authorization": "Bearer YOUR_TOKEN",\n'
            '    "Content-Type": "application/json"\n'
            "  },\n"
            f'  body: JSON.stringify({{ input: "{escaped}" }})\n'
            "}).then((response) => response.json());"
        ),
    }


async def run_public_agent(
    agent_id: str,
    user_input: str,
    base_url: str,
    orchestrator: OrchestratorService,
) -> dict:
    if is_direct_agent(agent_id):
        agent = get_agent_by_id(agent_id)
        if agent is None:
            raise AgentNotFoundError("Agent not found")

        prompt = f"{agent['system_prompt']}\n\nUser input:\n{user_input}\n\nAssistant response:"
        started = time.perf_counter()
        output = await OllamaClient().chat_text(prompt)
        timing_ms = round((time.perf_counter() - started) * 1000)
        return {
            "agentId": agent["id"],
            "name": agent["name"],
            "input": user_input,
            "output": normalize_output(output),
            "model": settings.ollama_model,
            "timingMs": timing_ms,
            "accessMode": "direct",
            "apiExamples": build_run_api_examples(base_url, agent["id"], agent["example_input"]),
            "metadata": {},
        }

    if agent_id not in orchestrator.private_cards:
        raise AgentNotFoundError("Agent not found")

    started = time.perf_counter()
    response = await orchestrator.orchestrate(
        query=user_input,
        conversation_id=f"public-run-{agent_id}",
        mode="a2a",
        target_agent_id=agent_id,
    )
    timing_ms = round((time.perf_counter() - started) * 1000)
    return {
        "agentId": agent_id,
        "name": orchestrator.get_public_agent_name(agent_id),
        "input": user_input,
        "output": response.answer,
        "model": settings.ollama_model,
        "timingMs": timing_ms,
        "accessMode": "orchestrated",
        "apiExamples": build_run_api_examples(
            base_url,
            agent_id,
            orchestrator.get_public_agent_example(agent_id),
        ),
        "metadata": {
            "agentResults": [model_to_dict(result) for result in response.agent_results],
            "tokenUsage": response.token_usage,
            "latencyMs": response.latency_ms,
        },
    }
