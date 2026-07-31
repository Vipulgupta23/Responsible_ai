from app.orchestrator.router import route_query


def test_router_sales():
    assert route_query("Show revenue by region") == ["sales_agent"]


def test_router_catalog():
    assert route_query("Which suppliers have the most products?") == ["catalog_agent"]


def test_router_mixed():
    routed = route_query("Which product generated the most revenue?")
    assert "sales_agent" in routed and "catalog_agent" in routed
