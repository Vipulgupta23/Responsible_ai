"""
Flask Application — Qwen Guardrail Chatbot
==========================================
Web application with chat UI and admin monitoring dashboard.
"""

import os
import uuid
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv

from guardrails.engine import GuardrailEngine
from llm.client import LLMClient

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")

# Initialize core components
engine = GuardrailEngine(config_dir="config")
llm_client = LLMClient()


def get_session_id():
    """Get or create a session ID."""
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())[:8]
    return session["session_id"]


def llm_callback(prompt: str, role: str) -> str:
    """Callback for the guardrail engine to call the LLM."""
    session_id = "default"
    role_addendum = engine.get_system_prompt_addendums(role)
    return llm_client.generate_response(
        prompt=prompt,
        role=role,
        session_id=session_id,
        role_addendum=role_addendum
    )


# ── Routes ──────────────────────────────────────────────────

@app.route("/")
def index():
    """Chat UI page."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Process a chat message through the guardrail pipeline."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid request"}), 400

    message = data.get("message", "").strip()
    role = data.get("role", "guest")
    sess_id = get_session_id()

    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    # Process through the full guardrail pipeline
    result = engine.process_query(
        prompt=message,
        role=role,
        session_id=sess_id,
        llm_callback=llm_callback
    )

    return jsonify({
        "response": result["response"],
        "blocked": result["blocked"],
        "session_info": result["session_info"],
        "guardrail_summary": _summarize_guardrails(result["guardrail_results"])
    })


@app.route("/admin/logs")
def admin_logs():
    """Admin monitoring dashboard."""
    return render_template("admin.html")


@app.route("/api/logs")
def api_logs():
    """API endpoint for fetching logs."""
    logs = engine.monitor.get_recent_logs(limit=100)
    stats = engine.monitor.get_stats()
    flagged = engine.monitor.get_flagged_sessions()
    return jsonify({
        "logs": logs,
        "stats": stats,
        "flagged_sessions": flagged
    })


@app.route("/api/llm-status")
def llm_status():
    """Check if the LLM backend is available."""
    available = llm_client.is_available()
    return jsonify({
        "available": available,
        "model": llm_client.model,
        "host": llm_client.host
    })


def _summarize_guardrails(results: dict) -> dict:
    """Create a user-friendly summary of guardrail results."""
    summary = {"all_passed": True, "checks": []}

    if "input" in results:
        for name, result in results["input"].items():
            passed = result.get("passed", True)
            check = {"name": name, "passed": passed}
            if not passed:
                summary["all_passed"] = False
            if name == "jailbreak":
                check["risk_score"] = result.get("risk_score", 0)
            summary["checks"].append(check)

    if "output" in results:
        for name, result in results["output"].items():
            passed = result.get("passed", True)
            check = {"name": f"output_{name}", "passed": passed}
            if not passed:
                summary["all_passed"] = False
            if name == "content_accuracy" and result.get("warnings"):
                check["has_warnings"] = True
            if name == "security" and result.get("redactions"):
                check["redactions"] = len(result["redactions"])
            summary["checks"].append(check)

    return summary


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  🛡️  Qwen Guardrail Chatbot")
    print("=" * 60)
    print(f"  Model:  {llm_client.model}")
    print(f"  Ollama: {llm_client.host}")
    print(f"  LLM:    {'✅ Connected' if llm_client.is_available() else '⚠️  Not connected'}")
    print("=" * 60)
    print("  Chat UI:  http://localhost:5001")
    print("  Admin:    http://localhost:5001/admin/logs")
    print("=" * 60 + "\n")

    app.run(debug=True, host="0.0.0.0", port=5001)
