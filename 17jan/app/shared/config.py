"""Environment-driven configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CARDS_DIR = ROOT_DIR / "cards"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"


@dataclass(frozen=True)
class Settings:
    app_name: str = "multiagent-a2a-benchmark"
    jwt_secret: str = os.getenv(
        "JWT_SECRET",
        "change-me-in-production-at-least-32-bytes",
    )
    jwt_issuer: str = os.getenv("JWT_ISSUER", "multiagent-a2a-benchmark")
    user_token_minutes: int = int(os.getenv("USER_TOKEN_MINUTES", "120"))
    service_token_minutes: int = int(os.getenv("SERVICE_TOKEN_MINUTES", "10"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    northwind_db_path: str = os.getenv(
        "NORTHWIND_DB_PATH",
        str(DATA_DIR / "northwind.db"),
    )
    memory_db_path: str = os.getenv(
        "MEMORY_DB_PATH",
        str(DATA_DIR / "memory.db"),
    )
    sales_agent_url: str = os.getenv("SALES_AGENT_URL", "http://127.0.0.1:8011")
    catalog_agent_url: str = os.getenv("CATALOG_AGENT_URL", "http://127.0.0.1:8012")
    orchestrator_url: str = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000")
    marketplace_url: str = os.getenv("MARKETPLACE_URL", "http://127.0.0.1:8001")


settings = Settings()
