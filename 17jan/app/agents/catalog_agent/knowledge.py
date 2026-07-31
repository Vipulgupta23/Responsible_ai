"""Catalog-domain knowledge scope."""

ALLOWED_TABLES = [
    "Products",
    "Suppliers",
    "Categories",
    "Order Details",
]

BUSINESS_RULES = [
    "Keep answers focused on products, suppliers, categories, pricing, and stock levels.",
    "For best-selling products use Order Details aggregated by ProductID.",
    "When the question is outside catalog scope, say so instead of guessing.",
]
