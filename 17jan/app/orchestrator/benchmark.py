"""Benchmark runner for A2A and baseline modes."""

from __future__ import annotations

import json
from pathlib import Path

from app.baseline.monolith import BaselineRuntime
from app.orchestrator.router import route_query
from app.orchestrator.synthesis import synthesize_answer
from app.orchestrator.a2a_client import A2AClient
from app.shared.config import BENCHMARKS_DIR
from app.shared.metrics import safe_mean
from app.shared.schemas import (
    AgentCard,
    BenchmarkQuestion,
    BenchmarkRow,
    BenchmarkSummary,
    TaskEnvelope,
)
from app.shared.utils import validate_model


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


async def run_a2a_benchmark(cards: dict[str, AgentCard], filename: str) -> BenchmarkSummary:
    questions = load_questions(filename)
    client = A2AClient()
    rows: list[BenchmarkRow] = []

    for question in questions:
        selected_ids = route_query(question.question)
        envelope = TaskEnvelope(
            task_id=f"bench-a2a-{question.id}",
            conversation_id=f"bench-{question.id}",
            user_query=question.question,
            task_type="query",
            context={"mode": "benchmark"},
            caller="orchestrator",
            memory_snippets=[],
        )
        results = await client.invoke_many([cards[agent_id] for agent_id in selected_ids], envelope)
        answer = await synthesize_answer(question.question, results)
        estimated_tokens = sum(sum(result.token_usage.values()) for result in results)
        latency_ms = sum(result.latency_ms for result in results)
        rows.append(
            BenchmarkRow(
                question_id=question.id,
                mode="a2a",
                category=question.category,
                question=question.question,
                response=answer,
                accuracy=score_answer(answer, question),
                latency_ms=latency_ms,
                estimated_tokens=estimated_tokens,
            )
        )

    return BenchmarkSummary(
        rows=rows,
        average_accuracy=safe_mean([row.accuracy for row in rows]),
        average_latency_ms=safe_mean([row.latency_ms for row in rows]),
        average_tokens=safe_mean([row.estimated_tokens for row in rows]),
    )


async def run_baseline_benchmark(filename: str) -> BenchmarkSummary:
    questions = load_questions(filename)
    runtime = BaselineRuntime()
    rows: list[BenchmarkRow] = []

    for question in questions:
        response = await runtime.answer(question.question, f"bench-baseline-{question.id}")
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
