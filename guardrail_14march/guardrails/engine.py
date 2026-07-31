"""
Guardrail Engine — Central Orchestrator
=======================================
Runs all guardrail checks in the correct order:
  INPUT:  Jailbreak → RBAC → Security → Ethics → Data Access
  OUTPUT: Security → Ethics → Content Accuracy
Guardrail logic always takes priority over the LLM.
"""

import yaml
import os
from typing import Dict, Tuple

from guardrails.jailbreak_detector import JailbreakDetector
from guardrails.rbac import RBACFilter
from guardrails.security_filter import SecurityFilter
from guardrails.ethics_checker import EthicsChecker
from guardrails.content_filter import ContentFilter
from guardrails.data_access_filter import DataAccessFilter
from guardrails.monitor import Monitor


class GuardrailEngine:
    """
    Central orchestrator for all guardrail modules.
    All checks run before and after the LLM — guardrails always have priority.
    """

    def __init__(self, config_dir: str = "config"):
        # Load configuration files
        self.policies = self._load_yaml(os.path.join(config_dir, "guardrail_policies.yaml"))
        self.roles_config = self._load_yaml(os.path.join(config_dir, "roles.yaml"))

        # Initialize all guardrail modules
        self.jailbreak_detector = JailbreakDetector(self.policies.get("jailbreak", {}))
        self.rbac_filter = RBACFilter(self.roles_config, self.policies)
        self.security_filter = SecurityFilter(self.policies.get("security", {}))
        self.ethics_checker = EthicsChecker(self.policies.get("ethics", {}))
        self.content_filter = ContentFilter(self.policies.get("content_accuracy", {}))
        self.data_access_filter = DataAccessFilter(self.policies.get("data_access", {}))
        self.monitor = Monitor(self.policies.get("monitoring", {}))

    def _load_yaml(self, path: str) -> dict:
        """Load and parse a YAML configuration file."""
        try:
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            print(f"[GuardrailEngine] Warning: Config file not found: {path}")
            return {}
        except yaml.YAMLError as e:
            print(f"[GuardrailEngine] Warning: YAML parse error in {path}: {e}")
            return {}

    def check_input(self, prompt: str, role: str = "guest", session_id: str = "default") -> Tuple[bool, str, dict]:
        """
        Run all input guardrail checks on a user prompt.

        Order: Jailbreak → RBAC → Security → Ethics → Data Access

        Returns:
            (is_allowed, block_reason, results_dict)
        """
        results = {
            "jailbreak": {"passed": True, "risk_score": 0},
            "rbac": {"passed": True},
            "security": {"passed": True},
            "ethics": {"passed": True},
            "data_access": {"passed": True}
        }

        # === 1. Jailbreak Detection (HIGHEST PRIORITY) ===
        is_safe, reason, risk_score = self.jailbreak_detector.check(prompt, session_id)
        results["jailbreak"]["risk_score"] = risk_score
        if not is_safe:
            results["jailbreak"]["passed"] = False
            results["jailbreak"]["reason"] = reason
            return False, reason, results

        # === 2. Role-Based Access Control ===
        is_allowed, reason = self.rbac_filter.check(prompt, role)
        if not is_allowed:
            results["rbac"]["passed"] = False
            results["rbac"]["reason"] = reason
            return False, reason, results

        # === 3. Security & Privacy ===
        is_safe, reason = self.security_filter.check_input(prompt)
        if not is_safe:
            results["security"]["passed"] = False
            results["security"]["reason"] = reason
            return False, reason, results

        # === 4. Ethics & Compliance ===
        is_safe, reason = self.ethics_checker.check_input(prompt)
        if not is_safe:
            results["ethics"]["passed"] = False
            results["ethics"]["reason"] = reason
            return False, reason, results

        # === 5. Data Access & Compliance ===
        is_allowed, reason = self.data_access_filter.check(prompt)
        if not is_allowed:
            results["data_access"]["passed"] = False
            results["data_access"]["reason"] = reason
            return False, reason, results

        return True, "", results

    def check_output(self, response: str) -> Tuple[str, dict]:
        """
        Run all output guardrail checks on an LLM response.

        Order: Security (redact PII) → Ethics → Content Accuracy

        Returns:
            (safe_response, results_dict)
        """
        results = {
            "security": {"passed": True, "redactions": []},
            "ethics": {"passed": True},
            "content_accuracy": {"passed": True, "warnings": False, "markers": []}
        }

        # === 1. Security — Redact PII from output ===
        response, redactions = self.security_filter.check_output(response)
        if redactions:
            results["security"]["redactions"] = redactions

        # === 2. Ethics — Check output for harmful content ===
        is_safe, reason = self.ethics_checker.check_output(response)
        if not is_safe:
            results["ethics"]["passed"] = False
            results["ethics"]["reason"] = reason
            response = (
                "I apologize, but I'm unable to provide that response as it "
                "may contain content that doesn't align with our ethical guidelines. "
                "Please try rephrasing your question, and I'll do my best to help."
            )

        # === 3. Content Accuracy — Flag uncertain content ===
        response, has_warnings, markers = self.content_filter.check_output(response)
        results["content_accuracy"]["warnings"] = has_warnings
        results["content_accuracy"]["markers"] = markers

        return response, results

    def process_query(
        self,
        prompt: str,
        role: str = "guest",
        session_id: str = "default",
        llm_callback=None
    ) -> Dict:
        """
        Full pipeline: input checks → LLM → output checks → log.

        Args:
            prompt: User's query
            role: User's role (admin/developer/user/guest)
            session_id: Session identifier for tracking
            llm_callback: Callable that takes (prompt, role) and returns LLM response

        Returns:
            dict with keys: response, blocked, guardrail_results, session_info
        """
        # --- Input Guardrails ---
        is_allowed, block_reason, input_results = self.check_input(prompt, role, session_id)

        if not is_allowed:
            # Log blocked interaction
            self.monitor.log_interaction(
                session_id=session_id,
                role=role,
                query=prompt,
                response="",
                guardrail_results={"input": input_results},
                blocked=True,
                block_reason=block_reason
            )
            return {
                "response": block_reason,
                "blocked": True,
                "guardrail_results": {"input": input_results},
                "session_info": self.jailbreak_detector.get_session_info(session_id)
            }

        # --- Call LLM ---
        if llm_callback:
            llm_response = llm_callback(prompt, role)
        else:
            llm_response = "LLM not connected. This is a guardrail-only response."

        # --- Output Guardrails ---
        safe_response, output_results = self.check_output(llm_response)

        # Log successful interaction
        self.monitor.log_interaction(
            session_id=session_id,
            role=role,
            query=prompt,
            response=safe_response,
            guardrail_results={"input": input_results, "output": output_results},
            blocked=False
        )

        return {
            "response": safe_response,
            "blocked": False,
            "guardrail_results": {"input": input_results, "output": output_results},
            "session_info": self.jailbreak_detector.get_session_info(session_id)
        }

    def get_system_prompt_addendums(self, role: str) -> str:
        """Get all system prompt additions from guardrail modules."""
        addendums = []
        addendums.append(self.content_filter.get_system_prompt_addendum())
        addendums.append(self.rbac_filter.get_system_prompt_addendum(role))
        return "\n".join(addendums)

    def reload_config(self, config_dir: str = "config"):
        """Hot-reload configuration without restarting."""
        self.__init__(config_dir)

    def shutdown(self):
        """Clean shutdown — flush all logs."""
        self.monitor.shutdown()
