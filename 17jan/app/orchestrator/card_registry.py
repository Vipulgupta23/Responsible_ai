"""Full and redacted card loading."""

from __future__ import annotations

import json
from pathlib import Path

from app.shared.config import CARDS_DIR
from app.shared.config import settings
from app.shared.schemas import AgentCard
from app.shared.utils import model_to_dict, validate_model


def load_full_cards() -> dict[str, AgentCard]:
    cards: dict[str, AgentCard] = {}
    for card_path in sorted(Path(CARDS_DIR).glob("*.card.json")):
        card = validate_model(AgentCard, json.loads(card_path.read_text()))
        if card.agent_id == "sales_agent":
            card.url = settings.sales_agent_url
        elif card.agent_id == "catalog_agent":
            card.url = settings.catalog_agent_url
        cards[card.agent_id] = card
    return cards


def load_public_registry() -> list[dict]:
    registry_path = Path(CARDS_DIR) / "public_registry.json"
    return json.loads(registry_path.read_text()) if registry_path.exists() else []


def redact_card(card: AgentCard) -> dict:
    payload = model_to_dict(card)
    payload["url"] = "internal://hidden"
    payload["visibility"] = "public"
    return payload
