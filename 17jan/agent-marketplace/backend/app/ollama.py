"""Ollama integration."""

from __future__ import annotations

import httpx

from app.config import settings


class OllamaError(Exception):
    def __init__(self, message: str, status_code: int = 502, details: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.details = details


async def generate_with_ollama(prompt: str) -> dict:
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                },
            )
    except httpx.HTTPError as exc:
        raise OllamaError("Unable to reach Ollama", details=str(exc)) from exc

    if response.status_code >= 400:
        raise OllamaError(
            f"Ollama request failed with {response.status_code}",
            details=response.text,
        )

    return response.json()
