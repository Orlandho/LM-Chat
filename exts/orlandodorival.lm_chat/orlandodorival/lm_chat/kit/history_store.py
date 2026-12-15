# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat session persistence. Pure Python: no omni imports; the directory is injected.

Owner: work piece (e), migration (port of v1 ``logic/chat_history.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..domain.messages import Message


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """List entry for one stored session. Times are Unix seconds."""

    id: str
    title: str
    updated_at: float
    message_count: int


@dataclass(frozen=True, slots=True)
class ChatSession:
    """A stored conversation, including tool calls, tool results and reasoning."""

    id: str
    title: str
    created_at: float
    updated_at: float
    messages: tuple[Message, ...]


class HistoryStore:
    """One JSON file per session in ``directory``; reads v1 session files too."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        """Return stored sessions, newest first. Unreadable files are skipped."""
        raise NotImplementedError("work piece (e)")

    def load(self, session_id: str) -> ChatSession:
        """Load one session.

        Raises:
            KeyError: no session with ``session_id``.
            ConfigError: the file exists but cannot be parsed.
        """
        raise NotImplementedError("work piece (e)")

    def save(self, session: ChatSession) -> None:
        """Write one session atomically."""
        raise NotImplementedError("work piece (e)")

    def delete(self, session_id: str) -> None:
        """Delete one session. Missing sessions are ignored."""
        raise NotImplementedError("work piece (e)")
