"""Metric helpers used in reports and responses."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from typing import Iterator


def estimate_tokens_from_text(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


@contextmanager
def timer() -> Iterator[list[float]]:
    holder = [time.perf_counter()]
    try:
        yield holder
    finally:
        holder[0] = (time.perf_counter() - holder[0]) * 1000
