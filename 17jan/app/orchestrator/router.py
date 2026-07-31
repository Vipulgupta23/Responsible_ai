"""Lightweight task router."""

from __future__ import annotations


SALES_KEYWORDS = {
    "revenue",
    "order",
    "orders",
    "customer",
    "customers",
    "sales",
    "employee",
    "shipper",
    "territory",
    "region",
}

CATALOG_KEYWORDS = {
    "product",
    "products",
    "supplier",
    "suppliers",
    "category",
    "categories",
    "inventory",
    "stock",
    "price",
    "pricing",
}


def route_query(query: str) -> list[str]:
    text = query.lower()
    matches = []
    if any(token in text for token in SALES_KEYWORDS):
        matches.append("sales_agent")
    if any(token in text for token in CATALOG_KEYWORDS):
        matches.append("catalog_agent")
    return matches or ["sales_agent", "catalog_agent"]
