"""Benchmark runner for A2A and baseline modes."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import BENCHMARKS_DIR
from app.metrics import safe_mean
from app.orchestrator import OrchestratorService, route_query
from app.schemas import BenchmarkQuestion, BenchmarkRow, BenchmarkSummary
from app.utils import validate_model


def load_questions(filename: str) -> list[BenchmarkQuestion]:
    data = json.loads((Path(BENCHMARKS_DIR) / filename).read_text())
    return [validate_model(BenchmarkQuestion, row) for row in data]


def score_answer(answer: str, question: BenchmarkQuestion) -> float:
    if not answer:
        return 0.0
    text = answer.lower()
    keyword_hits = sum(1 for keyword in question.keywords if keyword.lower() in text)
    keyword_score = keyword_hits / len(question.keywords) if question.keywords else 0.0
    numeric_score = 0.0
    for value in question.numeric_targets:
        if str(int(value)) in text or f"{value:.2f}" in text:
            numeric_score = 1.0
            break
    if question.numeric_targets and question.keywords:
        return (keyword_score + numeric_score) / 2
    return max(keyword_score, numeric_score)


async def run_a2a_benchmark(
    orchestrator: OrchestratorService,
    filename: str,
) -> BenchmarkSummary:
    questions = load_questions(filename)
    rows: list[BenchmarkRow] = []

    for question in questions:
        selected_ids = route_query(question.question)
        response = await orchestrator.orchestrate(
            query=question.question,
            conversation_id=f"bench-a2a-{question.id}",
            mode="a2a",
        )
        rows.append(
            BenchmarkRow(
                question_id=question.id,
                mode="a2a",
                category=question.category,
                question=question.question,
                response=response.answer,
                accuracy=score_answer(response.answer, question),
                latency_ms=response.latency_ms,
                estimated_tokens=response.token_usage.get("estimated_total_tokens", 0),
                error=None if selected_ids else "No route selected",
            )
        )

    return BenchmarkSummary(
        rows=rows,
        average_accuracy=safe_mean([row.accuracy for row in rows]),
        average_latency_ms=safe_mean([row.latency_ms for row in rows]),
        average_tokens=safe_mean([row.estimated_tokens for row in rows]),
    )


async def run_baseline_benchmark(
    orchestrator: OrchestratorService,
    filename: str,
) -> BenchmarkSummary:
    questions = load_questions(filename)
    rows: list[BenchmarkRow] = []

    for question in questions:
        response = await orchestrator.orchestrate(
            query=question.question,
            conversation_id=f"bench-baseline-{question.id}",
            mode="baseline",
        )
        rows.append(
            BenchmarkRow(
                question_id=question.id,
                mode="baseline",
                category=question.category,
                question=question.question,
                response=response.answer,
                accuracy=score_answer(response.answer, question),
                latency_ms=response.latency_ms,
                estimated_tokens=sum(response.token_usage.values()),
            )
        )

    return BenchmarkSummary(
        rows=rows,
        average_accuracy=safe_mean([row.accuracy for row in rows]),
        average_latency_ms=safe_mean([row.latency_ms for row in rows]),
        average_tokens=safe_mean([row.estimated_tokens for row in rows]),
    )
