"""Small compatibility helpers."""

from __future__ import annotations

from typing import Any


def model_to_dict(model: Any) -> dict:
    """Work with either Pydantic v1 or v2."""
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def validate_model(model_cls: Any, payload: dict) -> Any:
    """Work with either Pydantic v1 or v2 validation APIs."""
    if hasattr(model_cls, "model_validate"):
        return model_cls.model_validate(payload)
    return model_cls.parse_obj(payload)
