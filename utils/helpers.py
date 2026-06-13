"""General helper utilities for the HR Policy RAG assistant."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config import (
    EXPORTS_DIR,
    FEEDBACK_DIR,
    MSG_OLLAMA_UNAVAILABLE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

logger = logging.getLogger(__name__)


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in [EXPORTS_DIR, FEEDBACK_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def check_ollama_available(base_url: str = OLLAMA_BASE_URL) -> bool:
    """Check whether the Ollama server is reachable."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


def check_ollama_model_available(
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> bool:
    """Check whether a specific Ollama model is installed."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code != 200:
            return False
        models = response.json().get("models", [])
        model_names = [m.get("name", "") for m in models]
        # Match with or without tag suffix
        return any(model in name or name.startswith(model) for name in model_names)
    except (requests.RequestException, json.JSONDecodeError):
        return False


def get_ollama_status_message() -> str:
    """Return a user-friendly Ollama status message."""
    if not check_ollama_available():
        return MSG_OLLAMA_UNAVAILABLE
    if not check_ollama_model_available():
        return (
            f"Ollama is running but model '{OLLAMA_MODEL}' is not installed. "
            f"Run: ollama pull {OLLAMA_MODEL}"
        )
    return "Ollama is ready."


def format_timestamp(dt: Optional[datetime] = None) -> str:
    """Format a datetime as a readable timestamp string."""
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def export_chat_history(
    messages: List[Dict[str, Any]],
    session_id: str = "default",
) -> str:
    """
    Export chat history to a TXT file in the exports/ directory.

    Returns:
        Path to the exported file.
    """
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"chat_export_{session_id}_{timestamp}.txt"
    filepath = EXPORTS_DIR / filename

    lines = [
        "HR Policy Assistant - Chat Export",
        f"Exported: {format_timestamp()}",
        f"Session: {session_id}",
        "=" * 60,
        "",
    ]

    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        ts = msg.get("timestamp", "")
        lines.append(f"[{ts}] {role}:")
        lines.append(content)

        if msg.get("citations"):
            lines.append(f"Source: {msg['citations']}")
        if msg.get("confidence") is not None:
            lines.append(f"Confidence: {msg['confidence']}%")
        lines.append("")

    filepath.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Chat exported to %s", filepath)
    return str(filepath)


def save_feedback(
    message_id: str,
    feedback: str,
    question: str = "",
    answer: str = "",
    session_id: str = "default",
) -> None:
    """Store user feedback locally as JSON."""
    ensure_directories()
    feedback_file = FEEDBACK_DIR / f"feedback_{session_id}.jsonl"

    entry = {
        "message_id": message_id,
        "feedback": feedback,
        "question": question,
        "answer": answer,
        "session_id": session_id,
        "timestamp": format_timestamp(),
    }

    with open(feedback_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def load_feedback_stats(session_id: str = "default") -> Dict[str, int]:
    """Load feedback statistics for a session."""
    feedback_file = FEEDBACK_DIR / f"feedback_{session_id}.jsonl"
    stats = {"helpful": 0, "not_helpful": 0}

    if not feedback_file.exists():
        return stats

    with open(feedback_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                if entry.get("feedback") == "helpful":
                    stats["helpful"] += 1
                elif entry.get("feedback") == "not_helpful":
                    stats["not_helpful"] += 1
            except json.JSONDecodeError:
                continue

    return stats


def truncate_text(text: str, max_length: int = 300) -> str:
    """Truncate text for display with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
