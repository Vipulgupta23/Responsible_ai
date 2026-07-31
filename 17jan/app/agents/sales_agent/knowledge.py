"""Sales-domain knowledge scope."""

ALLOWED_TABLES = [
    "Customers",
    "Orders",
    "Order Details",
    "Employees",
    "Shippers",
    "Territories",
    "Region",
]

BUSINESS_RULES = [
    "Use Northwind-style joins between Orders and Order Details for sales totals.",
    "Prefer SUM(UnitPrice * Quantity * (1 - Discount)) for revenue calculations.",
    "Keep answers focused on customers, orders, employees, shippers, regions, and territories.",
]
