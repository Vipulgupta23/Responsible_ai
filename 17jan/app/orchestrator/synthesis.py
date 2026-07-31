"""Answer synthesis helpers."""

from __future__ import annotations

from app.shared.llm import OllamaClient
from app.shared.prompts import build_synthesis_prompt
from app.shared.schemas import TaskResult


async def synthesize_answer(user_query: str, results: list[TaskResult]) -> str:
    if len(results) == 1:
        return results[0].answer
    client = OllamaClient()
    prompt = build_synthesis_prompt(
        user_query,
        [{"agent_id": result.agent_id, "answer": result.answer} for result in results],
    )
    try:
        return await client.chat_text(prompt)
    except Exception:
        return "\n".join(f"- {result.answer}" for result in results)
