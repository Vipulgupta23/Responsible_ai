"""HTTP client for private agents."""

from __future__ import annotations

from typing import Iterable

import httpx

from app.shared.auth import create_service_token
from app.shared.schemas import AgentCard, TaskEnvelope, TaskResult


class A2AClient:
    async def invoke(self, card: AgentCard, envelope: TaskEnvelope) -> TaskResult:
        token = create_service_token(card.auth.audience)
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(f"{card.url}/tasks", json=envelope.dict(), headers=headers)
            response.raise_for_status()
            return TaskResult.parse_obj(response.json())

    async def invoke_many(self, cards: Iterable[AgentCard], envelope: TaskEnvelope) -> list[TaskResult]:
        results = []
        for card in cards:
            results.append(await self.invoke(card, envelope))
        return results
