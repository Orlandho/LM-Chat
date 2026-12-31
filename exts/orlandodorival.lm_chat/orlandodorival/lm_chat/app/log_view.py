# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``ChatView`` of a host that has no window: what its user has to know goes to the log (LMCHAT-104).

Each status is one line at info, and so is each reason why a message was not sent or a turn has no complete
answer, at warning. What was said in the chat is not logged: neither the prompts, nor the answers, nor the
tool calls. Only the text of an error comes as the model's server wrote it, cut and without keys
(``providers._http``), and a server can repeat part of the request there. What another module logs itself is
not repeated: the notices of ``ChatController.notify``, a chat that was saved as another one, a turn that
fails with a bug, and a request that the agent loop sends again or shorter.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from ..agent.events import (
    AgentEvent,
    AnotherModelAnswered,
    TemperatureLeftOut,
    TurnFinished,
    another_model_text,
    answer_notice,
    left_out_text,
)
from ..domain.messages import Message
from .activity import flat_line
from .chat import END_NOTICES, ChatView
from .history import SessionSummary
from .problems import Problem, error_text

_LOG = logging.getLogger(__name__)


def _log(level: int, text: str) -> None:
    """Log ``text`` as one line: a server's error message can have several, and codes for a terminal."""
    _LOG.log(level, "LM-Chat: %s", flat_line(text))


class LogView(ChatView):
    """Logs what a window would show around the conversation, and nothing of the conversation itself."""

    def set_status(self, text: str) -> None:
        """See ``ChatView.set_status``."""
        _log(logging.INFO, text)

    def turn_started(self, user_text: str, *, again: bool = False) -> None:
        """See ``ChatView.turn_started``: the status says it."""

    def message_not_sent(self, user_text: str, reason: str) -> None:
        """See ``ChatView.message_not_sent``."""
        _log(logging.WARNING, f"A message was not sent. {reason}")

    def show_event(self, event: AgentEvent) -> None:
        """See ``ChatView.show_event``: a setting that is not used, and what went wrong with the turn."""
        if isinstance(event, TemperatureLeftOut):
            _log(logging.WARNING, left_out_text(event))
        elif isinstance(event, AnotherModelAnswered):
            _log(logging.WARNING, another_model_text(event))
        if not isinstance(event, TurnFinished):
            return
        if event.error is not None:
            _log(logging.WARNING, error_text(event.error))
        for notice in (answer_notice(event), END_NOTICES.get(event.reason)):
            if notice:
                _log(logging.WARNING, notice)

    def turn_stopped(self) -> None:
        """See ``ChatView.turn_stopped``: the status says it."""

    def turn_failed(self, message: str) -> None:
        """See ``ChatView.turn_failed``: the controller logs the exception."""

    def show_notice(self, text: str) -> None:
        """See ``ChatView.show_notice``: ``ChatController``, or what saves the chats, logs it."""

    def show_messages(self, messages: Sequence[Message]) -> None:
        """See ``ChatView.show_messages``: they are in ``ChatController.history``."""

    def show_sessions(self, sessions: Sequence[SessionSummary], current_id: str) -> None:
        """See ``ChatView.show_sessions``: they are in ``ChatController.sessions``."""

    def show_discard_offer(self, text: str) -> None:
        """See ``ChatView.show_discard_offer``. ``text`` quotes prompts; the controller logs the reason."""
        if text:
            _log(logging.WARNING, "This chat stays open because it could not be saved.")

    def show_session_approval(self, active: bool) -> None:
        """See ``ChatView.show_session_approval``: without a window, nobody can give it."""

    def show_model(self, description: str) -> None:
        """See ``ChatView.show_model``: the status names it."""

    def show_busy(self, busy: bool) -> None:
        """See ``ChatView.show_busy``: the status says it."""

    def show_problems(self, problems: Sequence[Problem]) -> None:
        """See ``ChatView.show_problems``: the status, the turn and the MCP hub said it in the log."""
