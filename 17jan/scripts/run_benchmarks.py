"""Run orchestrator benchmarks through the HTTP API."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


async def main() -> None:
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
        token_response = await client.post("/auth/token", json={"username": "demo", "scopes": ["orchestrate"]})
        token = token_response.json()["access_token"]
        benchmark_response = await client.post(
            "/benchmark/run",
            json={"mode": "both", "question_file": "questions.json"},
            headers={"Authorization": f"Bearer {token}"},
        )
        benchmark_response.raise_for_status()
        print(benchmark_response.json())


if __name__ == "__main__":
    asyncio.run(main())
