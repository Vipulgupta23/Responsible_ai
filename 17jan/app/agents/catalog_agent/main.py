"""Catalog agent FastAPI entrypoint."""

from app.agents.service import AgentRuntime, create_agent_app
from app.agents.catalog_agent.knowledge import ALLOWED_TABLES, BUSINESS_RULES
from app.agents.catalog_agent.persona import PERSONA
from app.agents.catalog_agent.tools import load_memory, save_memory
from app.shared.config import CARDS_DIR


runtime = AgentRuntime(
    card_path=str(CARDS_DIR / "catalog_agent.card.json"),
    agent_id="catalog_agent",
    persona_name=PERSONA["name"],
    persona_role=PERSONA["role"],
    persona_style=PERSONA["style"],
    rules=BUSINESS_RULES,
    allowed_tables=ALLOWED_TABLES,
    load_memory_fn=load_memory,
    save_memory_fn=save_memory,
)

app = create_agent_app(runtime)
