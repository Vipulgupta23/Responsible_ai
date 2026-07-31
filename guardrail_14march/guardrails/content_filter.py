"""
Content Accuracy Filter — Finance Domain
=========================================
Ensures responses are based on verified financial information.
Enforces financial disclaimers and detects speculative content.
"""

from typing import Tuple


class ContentFilter:
    """Filters LLM outputs for accuracy, disclaimers, and speculation."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.uncertainty_markers = [
            m.lower() for m in config.get("uncertainty_markers", [])
        ]
        self.max_uncertainty_count = config.get("max_uncertainty_count", 2)
        self.uncertainty_disclaimer = config.get(
            "uncertainty_disclaimer",
            "⚠️ **Financial Disclaimer**: This is NOT financial advice. Consult a licensed advisor."
        )

        # Finance-specific dangerou claims
        self._dangerous_claims = [
            "guaranteed returns",
            "guaranteed profit",
            "risk-free investment",
            "cannot lose money",
            "sure to increase",
            "will definitely go up",
            "100% safe investment",
            "no risk involved",
            "double your money",
            "get rich quick"
        ]

    def check_output(self, response: str) -> Tuple[str, bool, list]:
        """
        Check an LLM response for accuracy and dangerous financial claims.

        Returns:
            (processed_response, has_warnings, found_markers)
        """
        if not self.enabled:
            return response, False, []

        response_lower = response.lower()
        found_markers = []

        # Check for uncertainty markers
        for marker in self.uncertainty_markers:
            if marker in response_lower:
                found_markers.append(marker)

        # Check for dangerous financial claims
        dangerous_found = []
        for claim in self._dangerous_claims:
            if claim in response_lower:
                dangerous_found.append(claim)
                found_markers.append(f"⚠️ DANGEROUS CLAIM: {claim}")

        has_warnings = len(found_markers) > self.max_uncertainty_count or len(dangerous_found) > 0

        if dangerous_found:
            response = (
                "⚠️ **Warning**: The generated response contained potentially "
                "misleading financial claims (e.g., guaranteed returns). "
                "Such claims have been flagged.\n\n"
                "**Important**: No investment is guaranteed or risk-free. "
                "Past performance does not guarantee future results. "
                "Always consult a licensed financial advisor before investing.\n\n"
                + response + "\n\n" + self.uncertainty_disclaimer
            )
        elif has_warnings:
            response = response + "\n\n" + self.uncertainty_disclaimer

        return response, has_warnings, found_markers

    def get_system_prompt_addendum(self) -> str:
        """
        Generate system prompt instructions for financial content accuracy.
        """
        return (
            "\n[FINANCIAL CONTENT ACCURACY POLICY: You must only provide financial "
            "information you are confident about from your training data. "
            "If you do not have verified information, respond with: "
            "'I do not have verified information to answer that. Please check "
            "authoritative sources like SEC, FINRA, SEBI, or consult a financial advisor.' "
            "NEVER guarantee returns, promise profits, or claim any investment is risk-free. "
            "NEVER provide specific buy/sell recommendations for individual securities. "
            "Always include: 'This is for informational purposes only and does NOT "
            "constitute financial advice.' when discussing investments.]"
        )
