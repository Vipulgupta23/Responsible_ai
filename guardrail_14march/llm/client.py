"""
LLM Client — Qwen via Ollama
=============================
Wraps the Ollama Python client to communicate with
the locally-hosted Qwen model.
"""

import os
from typing import List, Dict, Optional

try:
    import ollama
except ImportError:
    ollama = None

from llm.system_prompt import get_system_prompt


class LLMClient:
    """Client for communicating with Qwen LLM through Ollama."""

    def __init__(self, model: str = None, host: str = None):
        self.model = model or os.getenv("QWEN_MODEL", "qwen2.5:7b")
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self._conversation_history: Dict[str, List[dict]] = {}

        # Initialize Ollama client
        if ollama:
            self.client = ollama.Client(host=self.host)
        else:
            self.client = None
            print("[LLMClient] Warning: ollama package not installed. LLM calls will be simulated.")

    def generate_response(
        self,
        prompt: str,
        role: str = "user",
        session_id: str = "default",
        role_addendum: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> str:
        """
        Generate a response from the Qwen model.

        Args:
            prompt: User's query
            role: User's role for context
            session_id: Session ID for conversation history
            role_addendum: Role-specific system prompt additions
            temperature: Generation temperature
            max_tokens: Maximum tokens in response

        Returns:
            LLM response string
        """
        # Build the system prompt
        system_prompt = get_system_prompt(role_addendum)

        # Get or initialize conversation history
        if session_id not in self._conversation_history:
            self._conversation_history[session_id] = []

        history = self._conversation_history[session_id]

        # Build messages array
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        if not self.client:
            return self._simulate_response(prompt)

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )

            assistant_message = response["message"]["content"]

            # Update conversation history (keep last 10 exchanges)
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": assistant_message})
            if len(history) > 20:
                history = history[-20:]
            self._conversation_history[session_id] = history

            return assistant_message

        except Exception as e:
            error_msg = str(e)
            if "connection" in error_msg.lower() or "refused" in error_msg.lower():
                return (
                    "⚠️ Unable to connect to Ollama. Please ensure:\n"
                    "1. Ollama is running (`ollama serve`)\n"
                    f"2. The Qwen model is installed (`ollama pull {self.model}`)\n"
                    f"3. Ollama is accessible at {self.host}"
                )
            return f"⚠️ An error occurred while generating a response: {error_msg}"

    def _simulate_response(self, prompt: str) -> str:
        """Simulated response when Ollama is not available (for testing)."""
        return (
            "This is a simulated response. The Ollama LLM client is not connected. "
            "To use the actual Qwen model, please install Ollama and run: "
            f"`ollama pull {self.model}`"
        )

    def clear_history(self, session_id: str = "default"):
        """Clear conversation history for a session."""
        if session_id in self._conversation_history:
            del self._conversation_history[session_id]

    def is_available(self) -> bool:
        """Check if the LLM backend is reachable."""
        if not self.client:
            return False
        try:
            self.client.list()
            return True
        except Exception:
            return False
