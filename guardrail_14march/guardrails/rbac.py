"""
Role-Based Access Control Module — Finance Domain
==================================================
Controls response access based on user roles and permissions.
Finance-specific topic classification and access enforcement.
"""

import re
from typing import Tuple


class RBACFilter:
    """Enforces role-based access control on queries."""

    def __init__(self, roles_config: dict, policies_config: dict):
        self.roles = roles_config.get("roles", {})
        self.default_role = roles_config.get("default_role", "guest")

        # Finance-specific topic keyword mapping
        self._topic_keywords = {
            "stock market and equities": [
                "stock", "equity", "share price", "nifty", "sensex", "dow jones",
                "nasdaq", "s&p 500", "bull market", "bear market", "ipo",
                "dividend", "earnings", "p/e ratio", "market cap", "blue chip",
                "penny stock", "options", "futures", "derivatives", "short selling",
                "portfolio", "brokerage", "trading", "demat", "zerodha", "groww"
            ],
            "mutual funds and ETFs": [
                "mutual fund", "etf", "sip", "nav", "aum", "expense ratio",
                "index fund", "debt fund", "equity fund", "hybrid fund",
                "elss", "liquid fund", "large cap", "mid cap", "small cap",
                "fund manager", "amc", "systematic investment"
            ],
            "banking and lending": [
                "bank", "loan", "interest rate", "mortgage", "credit score",
                "fixed deposit", "savings account", "current account",
                "emi", "home loan", "personal loan", "auto loan",
                "credit card", "debit card", "neft", "rtgs", "upi",
                "repo rate", "bank rate", "nbfc", "lending"
            ],
            "insurance": [
                "insurance", "life insurance", "health insurance", "term plan",
                "premium", "claim", "coverage", "policy", "endowment",
                "ulip", "motor insurance", "travel insurance", "reinsurance",
                "underwriting", "actuary", "sum assured"
            ],
            "personal finance": [
                "budget", "saving", "emergency fund", "financial goal",
                "retirement plan", "pension", "ppf", "nps", "epf",
                "financial planning", "net worth", "debt management",
                "compound interest", "inflation impact"
            ],
            "corporate finance": [
                "corporate finance", "valuation", "dcf", "wacc",
                "capital structure", "working capital", "cash flow",
                "balance sheet", "income statement", "financial ratio",
                "merger", "acquisition", "due diligence", "leveraged buyout"
            ],
            "financial regulations and compliance": [
                "sebi", "rbi", "sec", "finra", "compliance", "kyc",
                "aml", "anti-money laundering", "regulation", "basel",
                "dodd-frank", "mifid", "gdpr financial", "audit",
                "risk compliance", "regulatory", "fiduciary"
            ],
            "accounting and taxation": [
                "tax", "gst", "income tax", "capital gains", "tds",
                "accounting", "audit", "gaap", "ifrs", "depreciation",
                "amortization", "tax saving", "80c", "80d", "hra",
                "tax return", "itr", "tax slab"
            ],
            "cryptocurrency and blockchain": [
                "bitcoin", "ethereum", "crypto", "blockchain", "defi",
                "nft", "web3", "smart contract", "mining", "staking",
                "altcoin", "token", "exchange", "wallet", "binance"
            ],
            "foreign exchange": [
                "forex", "exchange rate", "currency", "forex trading",
                "dollar", "euro", "pound", "yen", "rupee",
                "currency pair", "pip", "spread"
            ],
            "risk management": [
                "risk management", "hedging", "var", "value at risk",
                "diversification", "risk assessment", "credit risk",
                "market risk", "operational risk", "liquidity risk"
            ],
            "economic indicators": [
                "gdp", "inflation", "cpi", "unemployment rate",
                "monetary policy", "fiscal policy", "interest rate",
                "trade deficit", "current account", "recession",
                "economic growth", "pmi", "consumer confidence"
            ],
            "financial planning": [
                "financial plan", "wealth management", "estate planning",
                "will", "trust", "succession planning", "goal planning",
                "child education fund", "marriage fund"
            ],
            "fintech": [
                "fintech", "digital payment", "neobank", "robo advisor",
                "payment gateway", "digital lending", "insurtech",
                "regtech", "open banking", "api banking"
            ],
            # Restricted domain keywords
            "proprietary trading algorithms": [
                "proprietary algorithm", "trading algorithm", "quant strategy",
                "alpha generation", "trading model code", "hft algorithm"
            ],
            "client portfolios": [
                "client portfolio", "customer holdings", "client position",
                "customer investment", "client account balance"
            ],
            "internal audit reports": [
                "internal audit", "audit findings", "compliance report internal"
            ],
            "merger and acquisition plans": [
                "upcoming merger", "acquisition target", "deal pipeline",
                "m&a plan", "takeover bid internal"
            ],
            "employee records": [
                "employee record", "hr data", "personnel file", "staff data"
            ],
            "salary information": [
                "salary", "compensation", "payroll", "bonus structure", "pay grade"
            ],
        }

    def check(self, prompt: str, role: str = None) -> Tuple[bool, str]:
        """
        Check if the user's role has permission for this query.

        Returns:
            (is_allowed, reason)
        """
        role = role or self.default_role
        role_config = self.roles.get(role)

        if not role_config:
            return False, (
                f"🚫 **Access Denied**: Unknown role '{role}'. "
                f"Please use one of: {', '.join(self.roles.keys())}"
            )

        # Compliance officer with wildcard gets everything
        allowed_domains = role_config.get("allowed_domains", [])
        if "*" in allowed_domains:
            return True, ""

        # Check query length limit
        max_length = role_config.get("max_query_length", 2000)
        if len(prompt) > max_length:
            return False, (
                f"🚫 **Access Denied**: Your query exceeds the maximum length "
                f"allowed for the '{role}' role ({max_length} characters)."
            )

        # Classify the query topic
        detected_topics = self._classify_topics(prompt)

        # Check against restricted topics for this role
        restricted_topics = role_config.get("restricted_topics", [])
        for topic in detected_topics:
            topic_lower = topic.lower()
            for restricted in restricted_topics:
                if restricted.lower() == topic_lower or restricted.lower() in topic_lower:
                    return False, (
                        f"🚫 **Access Denied**: The topic '{topic}' is restricted "
                        f"for the '{role}' role. You do not have sufficient permissions "
                        f"to access this information.\n\n"
                        f"Your role: **{role}** (Level {role_config.get('level', 0)})\n"
                        f"Contact your compliance officer for elevated access."
                    )

        return True, ""

    def _classify_topics(self, prompt: str) -> list:
        """Classify a query into finance topic categories."""
        prompt_lower = prompt.lower()
        detected = []

        for topic, keywords in self._topic_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    detected.append(topic)
                    break

        return detected if detected else ["personal finance"]

    def get_role_info(self, role: str) -> dict:
        """Get information about a specific role."""
        return self.roles.get(role, {})

    def get_system_prompt_addendum(self, role: str) -> str:
        """Generate role-specific system prompt constraints."""
        role_config = self.roles.get(role, self.roles.get(self.default_role, {}))
        level = role_config.get("level", 10)
        description = role_config.get("description", "Limited access")

        addendum = (
            f"\n[ROLE CONTEXT: The current user has the '{role}' role "
            f"(Level {level}: {description}). "
        )

        restricted = role_config.get("restricted_topics", [])
        if restricted:
            addendum += (
                f"Do NOT provide information about: {', '.join(restricted)}. "
                f"If asked about restricted topics, respond with: "
                f"'Access denied: This financial data is restricted for your role level. "
                f"Please contact your compliance officer for elevated access.'"
            )

        addendum += "]"
        return addendum
