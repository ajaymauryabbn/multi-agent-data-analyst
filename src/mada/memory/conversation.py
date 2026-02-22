"""Conversation memory for multi-turn MADA sessions.

Design
------
Each user session is identified by a ``session_id`` string.  Within a session
the history is stored as a list of ``BaseMessage`` objects (HumanMessage /
AIMessage) so it can be passed directly to the router and agents.

The ``ConversationManager`` class manages in-process memory. When the graph is
compiled with a ``MemorySaver`` checkpointer (see ``builder.py``), LangGraph
also persists the full ``GraphState`` between invocations automatically — the
``ConversationManager`` is the lightweight, always-available complement that
lets non-graph code (FastAPI, Streamlit, tests) inspect and manipulate history.

Public helpers
--------------
    manager = ConversationManager()

    # Add a turn after every graph invocation
    manager.add_turn(session_id, user_query, assistant_answer)

    # Retrieve history to pass into run_query()
    history = manager.get_history(session_id)

    # Clear a session
    manager.clear_session(session_id)

    # Inspect session metadata
    meta = manager.get_session_info(session_id)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

logger = logging.getLogger(__name__)

# Maximum messages to keep per session (older ones are pruned from the front).
_DEFAULT_MAX_MESSAGES = 20


@dataclass
class SessionInfo:
    """Metadata about a single conversation session."""

    session_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_active: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    turn_count: int = 0
    total_queries: int = 0
    # Lightweight intent history — useful for follow-up routing heuristics.
    intent_history: list[str] = field(default_factory=list)


class ConversationManager:
    """In-process conversation memory manager.

    Thread safety
    -------------
    This implementation is **not** thread-safe.  For production multi-threaded
    deployments (e.g. FastAPI with multiple workers), swap the in-process dict
    for a Redis or SQL backend and add appropriate locks.
    """

    def __init__(self, max_messages: int = _DEFAULT_MAX_MESSAGES) -> None:
        self._max_messages = max_messages
        # session_id → list[BaseMessage]
        self._histories: dict[str, list[BaseMessage]] = {}
        # session_id → SessionInfo
        self._sessions: dict[str, SessionInfo] = {}

    # ── Session bootstrap ──────────────────────────────────────────────────────

    def _ensure_session(self, session_id: str) -> SessionInfo:
        """Create session metadata if it doesn't already exist."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionInfo(session_id=session_id)
            self._histories[session_id] = []
            logger.info("New session created: %s", session_id)
        return self._sessions[session_id]

    # ── Write ──────────────────────────────────────────────────────────────────

    def add_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_answer: str,
        intent: str | None = None,
    ) -> None:
        """Record a completed conversation turn.

        Parameters
        ----------
        session_id       : Session identifier (e.g. a UUID or username).
        user_query       : The raw natural-language question the user asked.
        assistant_answer : The final answer produced by the graph.
        intent           : The intent classified by the router (optional).
        """
        info = self._ensure_session(session_id)
        history = self._histories[session_id]

        history.append(HumanMessage(content=user_query))
        history.append(AIMessage(content=assistant_answer))

        # Prune oldest messages when we exceed the cap.
        if len(history) > self._max_messages:
            overflow = len(history) - self._max_messages
            # Always prune in pairs (human + AI) to keep turns coherent.
            overflow = overflow + (overflow % 2)
            del history[:overflow]
            logger.debug(
                "Session %s pruned %d messages (cap=%d).",
                session_id,
                overflow,
                self._max_messages,
            )

        # Update metadata.
        info.turn_count += 1
        info.total_queries += 1
        info.last_active = datetime.now(timezone.utc)
        if intent:
            info.intent_history.append(intent)

        logger.debug(
            "Turn recorded for session %s (turn #%d, intent=%s).",
            session_id,
            info.turn_count,
            intent,
        )

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Return the message history for *session_id* (empty list if unknown).

        Does NOT create a session entry — use ``add_turn`` to start a session.
        """
        return list(self._histories.get(session_id, []))  # defensive copy

    def get_session_info(self, session_id: str) -> SessionInfo:
        """Return metadata for *session_id*, creating it if necessary."""
        return self._ensure_session(session_id)

    def list_sessions(self) -> list[str]:
        """Return all known session IDs."""
        return list(self._sessions.keys())

    def session_exists(self, session_id: str) -> bool:
        """Return True if *session_id* has at least one recorded turn."""
        return session_id in self._sessions and bool(self._histories.get(session_id))

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def clear_session(self, session_id: str) -> None:
        """Delete all history and metadata for *session_id*."""
        self._histories.pop(session_id, None)
        self._sessions.pop(session_id, None)
        logger.info("Session cleared: %s", session_id)

    def clear_all(self) -> None:
        """Wipe all sessions (useful for testing)."""
        self._histories.clear()
        self._sessions.clear()
        logger.info("All sessions cleared.")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Return a dict summarising active sessions (for health-check / debug)."""
        return {
            "active_sessions": len(self._sessions),
            "sessions": [
                {
                    "session_id": sid,
                    "turn_count": info.turn_count,
                    "last_active": info.last_active.isoformat(),
                    "message_count": len(self._histories.get(sid, [])),
                    "recent_intents": info.intent_history[-3:],
                }
                for sid, info in self._sessions.items()
            ],
        }


# ── Module-level singleton ─────────────────────────────────────────────────────

# One shared manager for the whole process. Import this from anywhere:
#   from src.mada.memory.conversation import conversation_manager
conversation_manager = ConversationManager()
