"""
Ollama Client Utility
Shared helper to query the locally-running Ollama LLM.
"""

import json
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"


def query_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Send a prompt to the local Ollama instance and return the full text response.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,   # low temperature for deterministic extraction
        },
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to Ollama. Make sure it is running (ollama serve).")
        raise
    except Exception as e:
        print(f"[ERROR] Ollama query failed: {e}")
        raise
