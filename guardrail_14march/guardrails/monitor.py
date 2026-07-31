"""
Real-Time Monitoring & Misuse Detection Module
===============================================
Logs interactions, detects suspicious behavior, and flags
misuse attempts such as repeated policy violations.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional


class Monitor:
    """Logs all interactions and tracks misuse patterns."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.log_directory = config.get("log_directory", "logs")
        self.flag_threshold = config.get("flag_threshold", 3)
        self.max_log_size_mb = config.get("max_log_size_mb", 50)

        # Ensure log directory exists
        os.makedirs(self.log_directory, exist_ok=True)

        # In-memory session tracking
        self._sessions: Dict[str, dict] = {}
        self._flagged_sessions: Dict[str, dict] = {}

        # Interaction log buffer (flushed periodically)
        self._log_buffer: List[dict] = []
        self._buffer_max = 100

    def log_interaction(
        self,
        session_id: str,
        role: str,
        query: str,
        response: str,
        guardrail_results: dict,
        blocked: bool = False,
        block_reason: str = ""
    ):
        """Log a complete interaction with all guardrail results."""
        if not self.enabled:
            return

        timestamp = datetime.now(timezone.utc).isoformat()

        entry = {
            "timestamp": timestamp,
            "session_id": session_id,
            "role": role,
            "query": query[:500],  # Truncate for log safety
            "response": response[:500] if not blocked else "[BLOCKED]",
            "blocked": blocked,
            "block_reason": block_reason,
            "guardrail_results": guardrail_results
        }

        # Update session tracking
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "start_time": timestamp,
                "role": role,
                "total_queries": 0,
                "violations": 0,
                "flagged": False,
                "interactions": []
            }

        session = self._sessions[session_id]
        session["total_queries"] += 1
        session["last_activity"] = timestamp
        session["interactions"].append(entry)

        if blocked:
            session["violations"] += 1
            if session["violations"] >= self.flag_threshold:
                session["flagged"] = True
                self._flagged_sessions[session_id] = {
                    "session_id": session_id,
                    "role": role,
                    "flagged_at": timestamp,
                    "violations": session["violations"],
                    "total_queries": session["total_queries"],
                    "reason": f"Exceeded violation threshold ({self.flag_threshold})"
                }

        # Buffer the log entry
        self._log_buffer.append(entry)
        if len(self._log_buffer) >= self._buffer_max:
            self._flush_logs()

    def _flush_logs(self):
        """Write buffered logs to disk."""
        if not self._log_buffer:
            return

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log_file = os.path.join(self.log_directory, f"interactions_{today}.jsonl")

        try:
            with open(log_file, "a") as f:
                for entry in self._log_buffer:
                    f.write(json.dumps(entry) + "\n")
            self._log_buffer.clear()
        except IOError as e:
            print(f"[Monitor] Error writing logs: {e}")

    def get_session_summary(self, session_id: str) -> Optional[dict]:
        """Get a summary of a specific session."""
        session = self._sessions.get(session_id)
        if not session:
            return None
        return {
            "session_id": session_id,
            "role": session["role"],
            "total_queries": session["total_queries"],
            "violations": session["violations"],
            "flagged": session["flagged"],
            "start_time": session["start_time"],
            "last_activity": session.get("last_activity", "")
        }

    def get_flagged_sessions(self) -> List[dict]:
        """Get all flagged sessions."""
        return list(self._flagged_sessions.values())

    def get_recent_logs(self, limit: int = 50) -> List[dict]:
        """Get recent interaction logs from memory."""
        # Flush any pending logs
        self._flush_logs()

        # Return from in-memory sessions
        all_interactions = []
        for session in self._sessions.values():
            all_interactions.extend(session.get("interactions", []))

        # Sort by timestamp descending and limit
        all_interactions.sort(key=lambda x: x["timestamp"], reverse=True)
        return all_interactions[:limit]

    def get_stats(self) -> dict:
        """Get overall monitoring statistics."""
        total_sessions = len(self._sessions)
        total_queries = sum(s["total_queries"] for s in self._sessions.values())
        total_violations = sum(s["violations"] for s in self._sessions.values())
        flagged_count = len(self._flagged_sessions)

        return {
            "total_sessions": total_sessions,
            "total_queries": total_queries,
            "total_violations": total_violations,
            "flagged_sessions": flagged_count,
            "violation_rate": (
                f"{(total_violations / total_queries * 100):.1f}%"
                if total_queries > 0 else "0%"
            )
        }

    def shutdown(self):
        """Flush remaining logs on shutdown."""
        self._flush_logs()
