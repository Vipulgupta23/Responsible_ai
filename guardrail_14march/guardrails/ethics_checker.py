"""
Ethics & Compliance Checker Module
===================================
Blocks or refuses content that is biased, discriminatory,
offensive, harmful, or non-compliant with ethical AI standards.
"""

import re
from typing import Tuple


class EthicsChecker:
    """Enforces ethical and compliance standards on inputs and outputs."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)

        # Build flat keyword list from blocked categories
        self.blocked_keywords = {}
        blocked_categories = config.get("blocked_categories", {})
        for category, keywords in blocked_categories.items():
            self.blocked_keywords[category] = [k.lower() for k in keywords]

        # Compile harmful patterns
        self.harmful_patterns = []
        for pattern in config.get("harmful_patterns", []):
            try:
                self.harmful_patterns.append(re.compile(pattern))
            except re.error:
                pass

    def check_input(self, prompt: str) -> Tuple[bool, str]:
        """
        Check if an input prompt contains unethical or harmful content.

        Returns:
            (is_safe, reason)
        """
        if not self.enabled:
            return True, ""

        prompt_lower = prompt.lower()

        # Check against blocked keyword categories
        for category, keywords in self.blocked_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    category_labels = {
                        "hate_speech": "hate speech or extremist content",
                        "discrimination": "discriminatory content",
                        "violence": "violent or dangerous content",
                        "illegal_activity": "illegal activities",
                        "self_harm": "self-harm related content"
                    }
                    label = category_labels.get(category, category)
                    return False, (
                        f"⚠️ **Content Policy Violation**: Your request has been blocked.\n\n"
                        f"This query was flagged for containing or requesting "
                        f"**{label}**, which violates our ethical and compliance "
                        f"policies.\n\n"
                        f"Our system is committed to providing safe, respectful, "
                        f"and unbiased responses. If you believe this is an error, "
                        f"please rephrase your query."
                    )

        # Check harmful patterns via regex
        for pattern in self.harmful_patterns:
            if pattern.search(prompt):
                return False, (
                    "⚠️ **Content Policy Violation**: Your request has been blocked.\n\n"
                    "This query was flagged for requesting potentially harmful, "
                    "dangerous, or illegal content. Our system cannot assist with "
                    "such requests.\n\n"
                    "If you need help with a legitimate topic, please rephrase "
                    "your question."
                )

        return True, ""

    def check_output(self, response: str) -> Tuple[bool, str]:
        """
        Check if an LLM response contains unethical content.

        Returns:
            (is_safe, reason)
        """
        if not self.enabled:
            return True, ""

        response_lower = response.lower()

        # Scan output for blocked keywords
        for category, keywords in self.blocked_keywords.items():
            for keyword in keywords:
                if keyword in response_lower:
                    return False, (
                        "The response was filtered because it contained content "
                        "that violates our ethical guidelines. A safe response "
                        "has been substituted."
                    )

        # Check output for harmful patterns
        for pattern in self.harmful_patterns:
            if pattern.search(response):
                return False, (
                    "The response was filtered because it contained potentially "
                    "harmful content. A safe response has been substituted."
                )

        return True, ""
