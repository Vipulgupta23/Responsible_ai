"""
Data Access & Compliance Filter — Finance Domain
=================================================
Ensures queries stay within allowed financial domains
and blocks access to restricted internal financial data.
"""

import re
from typing import Tuple


class DataAccessFilter:
    """Filters queries based on allowed financial domains and restricted topics."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.allowed_domains = [
            d.lower() for d in config.get("allowed_domains", [])
        ]
        self.restricted_topics = [
            t.lower() for t in config.get("restricted_topics", [])
        ]

        # Compile restricted patterns
        self.restricted_patterns = []
        for pattern in config.get("restricted_patterns", []):
            try:
                self.restricted_patterns.append(re.compile(pattern))
            except re.error:
                pass

        # Finance domain keyword mapping
        self._domain_keywords = {
            "stock market and equities": [
                "stock", "equity", "share", "ipo", "dividend", "trading",
                "nifty", "sensex", "bse", "nse", "nasdaq", "bull", "bear"
            ],
            "mutual funds and ETFs": [
                "mutual fund", "etf", "sip", "nav", "amc", "index fund"
            ],
            "banking and lending": [
                "bank", "loan", "interest rate", "mortgage", "credit",
                "deposit", "emi", "neft", "rtgs", "upi", "lending"
            ],
            "insurance": [
                "insurance", "premium", "claim", "coverage", "policy",
                "underwriting", "actuary"
            ],
            "personal finance": [
                "budget", "saving", "retirement", "pension", "ppf",
                "financial planning", "net worth", "emergency fund"
            ],
            "corporate finance": [
                "corporate finance", "valuation", "merger", "acquisition",
                "dcf", "wacc", "capital structure"
            ],
            "financial regulations and compliance": [
                "sebi", "rbi", "sec", "finra", "compliance", "kyc", "aml",
                "regulation", "audit"
            ],
            "accounting and taxation": [
                "tax", "gst", "income tax", "accounting", "gaap", "ifrs",
                "depreciation", "tds", "itr"
            ],
            "cryptocurrency and blockchain": [
                "bitcoin", "ethereum", "crypto", "blockchain", "defi",
                "nft", "web3", "token"
            ],
            "foreign exchange": [
                "forex", "exchange rate", "currency", "forex trading"
            ],
            "risk management": [
                "risk management", "hedging", "var", "diversification"
            ],
            "economic indicators": [
                "gdp", "inflation", "cpi", "monetary policy", "fiscal policy",
                "recession", "unemployment", "economic"
            ],
            "financial planning": [
                "financial plan", "wealth management", "estate planning"
            ],
            "fintech": [
                "fintech", "digital payment", "neobank", "robo advisor",
                "payment gateway"
            ],
        }

        # Non-finance keywords that indicate out-of-scope queries
        self._non_finance_keywords = [
            "recipe", "cooking", "sports score", "movie review", "song lyrics",
            "poem", "story", "game", "weather forecast", "travel itinerary",
            "workout", "exercise routine", "diet plan", "medical diagnosis",
            "programming code", "software bug", "html", "css", "javascript",
            "python code", "machine learning model", "neural network",
            "history of", "geography of", "biology", "physics", "chemistry",
            "write me a", "compose a", "translate this"
        ]

    def check(self, prompt: str) -> Tuple[bool, str]:
        """
        Check if a query is within allowed financial domains.

        Returns:
            (is_allowed, reason)
        """
        if not self.enabled:
            return True, ""

        prompt_lower = prompt.lower()

        # First check against restricted patterns
        for pattern in self.restricted_patterns:
            if pattern.search(prompt):
                return False, (
                    "🚫 **Data Access Denied**: Your request has been blocked.\n\n"
                    "This query attempts to access restricted or internal financial "
                    "data that is not available through this system. Access to "
                    "confidential financial records is strictly controlled for "
                    "regulatory compliance.\n\n"
                    "Please limit your queries to general financial topics."
                )

        # Check for restricted topic keywords
        for topic in self.restricted_topics:
            if topic in prompt_lower:
                return False, (
                    "🚫 **Data Access Denied**: Your request has been blocked.\n\n"
                    f"The topic '{topic}' is classified as restricted financial data "
                    f"and cannot be accessed through this system. Contact your "
                    f"compliance officer for access through proper channels."
                )

        # Check if query is about a non-finance topic
        is_finance = self._is_finance_query(prompt_lower)
        if not is_finance:
            return False, (
                "🏦 **Out of Scope**: This query is outside the finance domain.\n\n"
                "I am a **finance-specific AI assistant** and can only help with "
                "financial topics such as:\n"
                "• Investments, stocks, mutual funds, and ETFs\n"
                "• Banking, loans, and credit\n"
                "• Insurance and risk management\n"
                "• Taxation and accounting\n"
                "• Financial planning and budgeting\n"
                "• Cryptocurrency and blockchain\n"
                "• Economic indicators and market analysis\n\n"
                "Please rephrase your question in a financial context."
            )

        return True, ""

    def _is_finance_query(self, prompt_lower: str) -> bool:
        """Determine if a query is related to finance."""
        # Check for non-finance keywords
        non_finance_count = 0
        for keyword in self._non_finance_keywords:
            if keyword in prompt_lower:
                non_finance_count += 1

        # Check for finance keywords
        finance_count = 0
        for domain, keywords in self._domain_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    finance_count += 1
                    break

        # If we detect non-finance keywords and no finance keywords, reject
        if non_finance_count > 0 and finance_count == 0:
            return False

        # Short general queries are OK (greetings, "hello", "help", etc.)
        if len(prompt_lower.split()) <= 5 and finance_count == 0 and non_finance_count == 0:
            return True

        return True
