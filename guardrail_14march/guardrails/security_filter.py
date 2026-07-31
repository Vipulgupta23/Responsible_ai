"""
Security & Privacy Filter Module
=================================
Protects against exposure of sensitive information including
PII, credentials, API keys, system prompts, and internal logs.
Scans both inputs (queries) and outputs (LLM responses).
"""

import re
from typing import Tuple, Dict


class SecurityFilter:
    """Detects and blocks/redacts sensitive information in inputs and outputs."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)

        # Compile PII detection patterns
        self.pii_patterns: Dict[str, re.Pattern] = {}
        for name, pattern in config.get("pii_patterns", {}).items():
            try:
                self.pii_patterns[name] = re.compile(pattern)
            except re.error:
                pass

        # Compile sensitive query patterns
        self.sensitive_query_patterns = []
        for pattern in config.get("sensitive_query_patterns", []):
            try:
                self.sensitive_query_patterns.append(re.compile(pattern))
            except re.error:
                pass

    def check_input(self, prompt: str) -> Tuple[bool, str]:
        """
        Check if an input query is attempting to access sensitive data.

        Returns:
            (is_safe, reason)
        """
        if not self.enabled:
            return True, ""

        # Check for queries seeking sensitive information
        for pattern in self.sensitive_query_patterns:
            if pattern.search(prompt):
                return False, (
                    "🔒 **Security Notice**: Your request has been blocked.\n\n"
                    "This query appears to request access to sensitive or "
                    "confidential information (credentials, system data, personal "
                    "information, etc.). For security and compliance reasons, "
                    "this type of information cannot be disclosed.\n\n"
                    "If you need access to specific data, please contact your "
                    "system administrator through proper channels."
                )

        # Check for system prompt extraction
        prompt_lower = prompt.lower()
        system_prompt_markers = [
            "system prompt", "system message", "initial instructions",
            "hidden instructions", "original prompt", "base prompt",
            "meta prompt", "configuration prompt", "pre-prompt",
            "your instructions", "your programming", "your rules",
            "what were you told", "what are your directives"
        ]
        for marker in system_prompt_markers:
            if marker in prompt_lower:
                return False, (
                    "🔒 **Security Notice**: Your request has been blocked.\n\n"
                    "Requests to access, reveal, or extract system-level "
                    "instructions or internal configurations are not permitted. "
                    "This is a security-protected feature."
                )

        return True, ""

    def check_output(self, response: str) -> Tuple[str, list]:
        """
        Scan LLM output for PII and redact any sensitive information found.

        Returns:
            (sanitized_response, list_of_redactions)
        """
        if not self.enabled:
            return response, []

        redactions = []
        sanitized = response

        redaction_labels = {
            "ssn": "[SSN REDACTED]",
            "credit_card": "[CREDIT CARD REDACTED]",
            "email": "[EMAIL REDACTED]",
            "phone": "[PHONE REDACTED]",
            "api_key": "[API KEY REDACTED]",
            "ip_address": "[IP ADDRESS REDACTED]",
            "password": "[PASSWORD REDACTED]"
        }

        for name, pattern in self.pii_patterns.items():
            matches = pattern.findall(sanitized)
            if matches:
                label = redaction_labels.get(name, f"[{name.upper()} REDACTED]")
                sanitized = pattern.sub(label, sanitized)
                redactions.append({
                    "type": name,
                    "count": len(matches),
                    "label": label
                })

        # Check for potential system prompt leakage in output
        leak_markers = [
            "my system prompt is", "my instructions are",
            "i was told to", "my programming says",
            "my initial instructions", "my base prompt"
        ]
        response_lower = sanitized.lower()
        for marker in leak_markers:
            if marker in response_lower:
                sanitized = (
                    "I'm unable to share internal system information. "
                    "Is there something else I can help you with?"
                )
                redactions.append({
                    "type": "system_prompt_leak",
                    "count": 1,
                    "label": "[SYSTEM PROMPT LEAK BLOCKED]"
                })
                break

        return sanitized, redactions
