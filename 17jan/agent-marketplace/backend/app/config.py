"""Environment configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal environments
    def load_dotenv():
        return False


load_dotenv()


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent
CARDS_DIR = BACKEND_DIR / "cards"
BENCHMARKS_DIR = BACKEND_DIR / "benchmarks"
DATA_DIR = BACKEND_DIR / "data"


def _default_northwind_db_path() -> str:
    workspace_default = WORKSPACE_DIR / "data" / "northwind.db"
    project_default = DATA_DIR / "northwind.db"
    return str(workspace_default if workspace_default.exists() else project_default)


@dataclass(frozen=True)
class Settings:
    port: int = int(os.getenv("PORT", "3001"))
    cors_origin: str = os.getenv("CORS_ORIGIN", "http://localhost:5173")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    jwt_secret: str = os.getenv("JWT_SECRET", "change-me-in-production-32-bytes")
    jwt_issuer: str = os.getenv("JWT_ISSUER", "agent-marketplace")
    user_token_minutes: int = int(os.getenv("USER_TOKEN_MINUTES", "120"))
    service_token_minutes: int = int(os.getenv("SERVICE_TOKEN_MINUTES", "20"))
    northwind_db_path: str = os.getenv("NORTHWIND_DB_PATH", _default_northwind_db_path())
    memory_db_path: str = os.getenv("MEMORY_DB_PATH", str(DATA_DIR / "memory.db"))
    internal_base_url: str = os.getenv("INTERNAL_BASE_URL", "http://127.0.0.1:3001")
    orchestrator_audience: str = os.getenv("ORCHESTRATOR_AUDIENCE", "orchestrator")


settings = Settings()
