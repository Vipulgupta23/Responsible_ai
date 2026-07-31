"""Simple metrics helpers."""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager


def estimate_tokens_from_text(text: str) -> int:
    return max(1, len(text or "") // 4) if text else 0


def safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


@contextmanager
def timer():
    start = time.perf_counter()
    box = [0.0]
    try:
        yield box
    finally:
        box[0] = round((time.perf_counter() - start) * 1000, 2)
