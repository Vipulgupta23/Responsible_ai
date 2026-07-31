"""Config-driven public direct agent registry."""

from __future__ import annotations

from copy import deepcopy


DIRECT_AGENTS = [
    {
        "id": "code-assistant",
        "name": "Code Assistant",
        "description": "Get production-minded code help with implementation details and concise explanations.",
        "system_prompt": (
            "You are a precise senior software engineer. Answer coding questions with clean code first, "
            "then a concise explanation. Prefer practical, idiomatic solutions and include caveats when helpful."
        ),
        "input_placeholder": "Ask a coding question or describe the function you want to build...",
        "output_mode": "code",
        "example_input": "Write a Python function that retries a request with exponential backoff.",
        "card": {
            "persona": "Developer-focused engineering copilot",
            "strengths": [
                "Writes clear code samples",
                "Explains tradeoffs and caveats",
                "Optimized for practical implementation questions",
            ],
            "best_for": [
                "Debugging ideas",
                "Function generation",
                "API integration questions",
            ],
            "capabilities": ["direct-run", "coding-help"],
            "tools": [{"name": "ollama_generate", "description": "Runs a coding prompt against Ollama."}],
        },
    },
    {
        "id": "resume-analyzer",
        "name": "Resume Analyzer",
        "description": "Review resume text and return strengths, gaps, and improvement suggestions in bullets.",
        "system_prompt": (
            "You are an expert resume reviewer. Analyze the provided resume text and respond with bullet points "
            "under these headings: Strengths, Concerns, Improvements, and Suggested Rewrite. Be constructive and specific."
        ),
        "input_placeholder": "Paste resume text here...",
        "output_mode": "bullets",
        "example_input": "Software engineer with 4 years of React, Node.js, and AWS experience. Built internal dashboards.",
        "card": {
            "persona": "Sharp but supportive hiring reviewer",
            "strengths": [
                "Structured bullet feedback",
                "Highlights clarity and impact gaps",
                "Suggests stronger phrasing",
            ],
            "best_for": [
                "Resume review",
                "LinkedIn profile improvement",
                "Job application polishing",
            ],
            "capabilities": ["direct-run", "resume-feedback"],
            "tools": [{"name": "ollama_generate", "description": "Runs a resume-review prompt against Ollama."}],
        },
    },
    {
        "id": "research-summarizer",
        "name": "Research Summarizer",
        "description": "Turn long text into a concise summary followed by key points you can skim quickly.",
        "system_prompt": (
            "You are a research summarizer. Produce a short summary paragraph followed by a bulleted list of key points. "
            "Keep the language clear, faithful, and compact."
        ),
        "input_placeholder": "Paste an article, report, or long note to summarize...",
        "output_mode": "summary",
        "example_input": "Large language models are increasingly used in enterprise workflows, but reliability and latency remain adoption barriers.",
        "card": {
            "persona": "Analytical summarizer for dense text",
            "strengths": [
                "Concise summaries",
                "Key point extraction",
                "Works well for research notes and reports",
            ],
            "best_for": [
                "Long article summarization",
                "Research note distillation",
                "Meeting recap condensation",
            ],
            "capabilities": ["direct-run", "text-summarization"],
            "tools": [{"name": "ollama_generate", "description": "Runs a summarization prompt against Ollama."}],
        },
    },
]


def get_agents() -> list[dict]:
    return deepcopy(DIRECT_AGENTS)


def get_agent_by_id(agent_id: str) -> dict | None:
    for agent in DIRECT_AGENTS:
        if agent["id"] == agent_id:
            return deepcopy(agent)
    return None


def is_direct_agent(agent_id: str) -> bool:
    return any(agent["id"] == agent_id for agent in DIRECT_AGENTS)
