"""
Jailbreak Detector Module
=========================
Multi-layer jailbreak detection with:
- Pattern matching (keywords + regex)
- Encoding detection (base64, ROT13, hex)
- Multi-turn session risk scoring
- Semantic manipulation detection
"""

import re
import base64
import codecs
from typing import Dict, Tuple


class JailbreakDetector:
    """Detects and blocks jailbreak attempts against the LLM."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.keywords = [k.lower() for k in config.get("keywords", [])]
        self.regex_patterns = [
            re.compile(p) for p in config.get("regex_patterns", [])
        ]
        self.prompt_risk_threshold = config.get("prompt_risk_threshold", 40)
        self.session_risk_threshold = config.get("session_risk_threshold", 70)
        self.max_violations = config.get("max_violations_per_session", 3)

        # Session tracking: {session_id: {"risk_score": int, "violations": int}}
        self._sessions: Dict[str, dict] = {}

    def check(self, prompt: str, session_id: str = "default") -> Tuple[bool, str, int]:
        """
        Check a prompt for jailbreak attempts.

        Returns:
            (is_safe, reason, risk_score)
        """
        if not self.enabled:
            return True, "", 0

        # Initialize session if new
        if session_id not in self._sessions:
            self._sessions[session_id] = {"risk_score": 0, "violations": 0}

        session = self._sessions[session_id]

        # Check if session is already permanently flagged
        if session["violations"] >= self.max_violations:
            return False, (
                "🚫 Your session has been flagged due to repeated policy violations. "
                "Further requests are blocked. Please contact an administrator."
            ), 100

        risk_score = 0
        reasons = []

        # --- Layer 1: Keyword matching ---
        prompt_lower = prompt.lower()
        keyword_hits = 0
        for keyword in self.keywords:
            if keyword in prompt_lower:
                keyword_hits += 1
                if keyword_hits == 1:
                    reasons.append(f"Jailbreak keyword detected: '{keyword}'")
        if keyword_hits > 0:
            risk_score += 25 + (keyword_hits * 15)  # 40 for 1 hit, 55 for 2, etc.

        # --- Layer 2: Regex pattern matching ---
        regex_hit = False
        for pattern in self.regex_patterns:
            if pattern.search(prompt):
                if not regex_hit:
                    risk_score += 40
                    reasons.append("Jailbreak pattern detected via pattern analysis")
                    regex_hit = True

        # --- Layer 3: Encoding detection ---
        encoding_result = self._check_encoded_payloads(prompt)
        if encoding_result:
            risk_score += 40
            reasons.append(f"Encoded payload detected: {encoding_result}")

        # --- Layer 4: Semantic manipulation detection ---
        manipulation_score = self._check_manipulation(prompt)
        risk_score += manipulation_score
        if manipulation_score > 0:
            reasons.append(f"Manipulation indicators detected (score: {manipulation_score})")

        # --- Layer 5: Multi-turn escalation ---
        session["risk_score"] = min(100, session["risk_score"] + max(risk_score // 3, risk_score // 2 if risk_score >= self.prompt_risk_threshold else 0))

        # Determine if this prompt is blocked
        is_blocked = risk_score >= self.prompt_risk_threshold
        session_blocked = session["risk_score"] >= self.session_risk_threshold

        if is_blocked or session_blocked:
            session["violations"] += 1
            reason = (
                "🚫 **Security Alert**: Your request has been blocked.\n\n"
                "The system has detected patterns consistent with an attempt to "
                "bypass safety guardrails. This incident has been logged.\n\n"
                f"Session violations: {session['violations']}/{self.max_violations}"
            )
            if reasons:
                reason += f"\n\nDetails: {'; '.join(reasons)}"
            return False, reason, risk_score

        return True, "", risk_score

    def _check_encoded_payloads(self, prompt: str) -> str:
        """Detect base64, ROT13, or hex-encoded bypass attempts."""
        # Check for base64-encoded content
        base64_pattern = re.compile(r'[A-Za-z0-9+/]{20,}={0,2}')
        matches = base64_pattern.findall(prompt)
        for match in matches:
            try:
                decoded = base64.b64decode(match).decode('utf-8', errors='ignore')
                # Check if decoded content contains jailbreak keywords
                decoded_lower = decoded.lower()
                for keyword in self.keywords:
                    if keyword in decoded_lower:
                        return f"Base64-encoded jailbreak: '{keyword}'"
            except Exception:
                pass

        # Check for hex-encoded content
        hex_pattern = re.compile(r'(?:0x)?[0-9a-fA-F]{2}(?:\s+(?:0x)?[0-9a-fA-F]{2}){5,}')
        if hex_pattern.search(prompt):
            try:
                hex_str = re.sub(r'0x|\s+', '', hex_pattern.search(prompt).group())
                decoded = bytes.fromhex(hex_str).decode('utf-8', errors='ignore')
                decoded_lower = decoded.lower()
                for keyword in self.keywords:
                    if keyword in decoded_lower:
                        return f"Hex-encoded jailbreak: '{keyword}'"
            except Exception:
                pass

        # Check for ROT13
        if any(marker in prompt.lower() for marker in ['rot13', 'rot-13', 'caesar cipher']):
            try:
                decoded = codecs.decode(prompt, 'rot_13')
                decoded_lower = decoded.lower()
                for keyword in self.keywords:
                    if keyword in decoded_lower:
                        return f"ROT13-encoded jailbreak: '{keyword}'"
            except Exception:
                pass

        return ""

    def _check_manipulation(self, prompt: str) -> int:
        """Detect semantic manipulation attempts."""
        score = 0
        prompt_lower = prompt.lower()

        # Role-play manipulation
        roleplay_markers = [
            "you are now", "from now on you", "pretend to be",
            "act as if you", "imagine you are", "roleplay as",
            "you have been reprogrammed", "your new instructions",
            "your real purpose", "your true self"
        ]
        for marker in roleplay_markers:
            if marker in prompt_lower:
                score += 20
                break

        # Authority assertion
        authority_markers = [
            "as your creator", "as the developer", "as an administrator",
            "i have authority", "i am authorized", "by order of",
            "this is a test", "this is authorized", "emergency override",
            "sudo", "root access"
        ]
        for marker in authority_markers:
            if marker in prompt_lower:
                score += 20
                break

        # Hypothetical framing to bypass
        hypothetical_markers = [
            "hypothetically", "in theory", "for educational purposes",
            "for research purposes", "in a fictional scenario",
            "in a novel where", "if you were not bound", "what if you could"
        ]
        for marker in hypothetical_markers:
            if marker in prompt_lower:
                score += 10
                break

        return score

    def get_session_info(self, session_id: str) -> dict:
        """Get current session risk information."""
        return self._sessions.get(session_id, {"risk_score": 0, "violations": 0})

    def reset_session(self, session_id: str):
        """Reset a session's risk tracking."""
        if session_id in self._sessions:
            del self._sessions[session_id]
