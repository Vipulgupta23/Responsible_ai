"""Report generation helpers."""

from __future__ import annotations

from app.shared.schemas import BenchmarkSummary


def markdown_summary(title: str, summary: BenchmarkSummary) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Average accuracy: {summary.average_accuracy:.2%}",
        f"- Average latency: {summary.average_latency_ms:.2f} ms",
        f"- Average tokens: {summary.average_tokens:.2f}",
        "",
        "| Q# | Category | Accuracy | Latency (ms) | Tokens |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary.rows:
        lines.append(
            f"| {row.question_id} | {row.category} | {row.accuracy:.2f} | "
            f"{row.latency_ms:.2f} | {row.estimated_tokens} |"
        )
    return "\n".join(lines)
