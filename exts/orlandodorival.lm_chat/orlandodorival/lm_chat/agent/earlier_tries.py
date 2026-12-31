# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the turns for one message did before they failed, so that the next does not repeat it (LMCHAT-133).

An error can end a turn that already changed the stage. The change stays, and the user can send the same
message again. The model then has the failed turn in the conversation, with its calls and their results, but
the message asks for all of it once more. So that message carries a note of the app about what ran
(``_conversation.AGAIN_NOTE``). Only the request has the note: ``app.chat`` takes it out of the chat again.

``EarlierTries`` hears the events of the turns, and not only the messages that they leave, because a turn
that a bug ends leaves none.
"""

from __future__ import annotations

from ..domain.messages import ToolCall, ToolResult
from ..domain.tools import ToolEffect
from ._conversation import STOPPED_RUNNING_TEXT, again_note, changes_among
from .events import AgentEvent, ToolCallFinished, ToolCallStarted


class EarlierTries:
    """What ran in the turns for one message, up to now."""

    def __init__(self) -> None:
        self._effects: dict[str, ToolEffect] = {}
        self._ended: list[ToolResult] = []
        self._running: ToolCall | None = None

    def begin(self) -> None:
        """A turn starts. A bug can have ended the one before while a call ran."""
        self._ended, self._running = self._results, None

    def see(self, event: AgentEvent) -> None:
        """An event of the turn that runs."""
        if isinstance(event, ToolCallStarted):
            self._effects[event.call.name] = event.effect
            self._running = event.call
        elif isinstance(event, ToolCallFinished):
            self._ended.append(event.result)
            self._running = None

    @property
    def changed_the_stage(self) -> bool:
        """Whether a tool that changes the stage did so, as far as is known."""
        return any(self._effects.get(result.tool_name) is ToolEffect.WRITE for result in self._changes)

    @property
    def changes(self) -> int:
        """How many calls changed something, on the stage or elsewhere, or may have."""
        return len(self._changes)

    @property
    def note(self) -> str:
        """What the same message has to say to the model when it is sent again; "" if nothing changed."""
        return again_note(self._results, self._effects)

    @property
    def _results(self) -> list[ToolResult]:
        call = self._running
        if call is None:
            return self._ended
        return [*self._ended, ToolResult(call.id, call.name, STOPPED_RUNNING_TEXT, is_error=True)]

    @property
    def _changes(self) -> list[ToolResult]:
        return changes_among(self._results, self._effects)
