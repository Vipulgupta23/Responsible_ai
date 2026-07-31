"""Formatting and compatibility helpers."""

from __future__ import annotations

from typing import Any


def build_prompt(system_prompt: str, user_input: str) -> str:
    return f"{system_prompt}\n\nUser input:\n{user_input}\n\nAssistant response:"


def normalize_output(output: str) -> str:
    return str(output or "").replace("\r\n", "\n").strip()


def model_to_dict(model: Any) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def validate_model(model_cls: Any, payload: dict) -> Any:
    if hasattr(model_cls, "model_validate"):
        return model_cls.model_validate(payload)
    return model_cls.parse_obj(payload)
