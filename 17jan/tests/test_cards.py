from app.orchestrator.card_registry import load_full_cards, load_public_registry


def test_cards_load():
    cards = load_full_cards()
    assert "sales_agent" in cards
    assert "catalog_agent" in cards
    assert cards["sales_agent"].visibility == "private"


def test_public_registry_is_redacted():
    registry = load_public_registry()
    assert registry
    assert "url" not in registry[0]
