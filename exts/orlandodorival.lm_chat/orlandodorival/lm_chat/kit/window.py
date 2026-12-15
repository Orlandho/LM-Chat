# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat window (omni.ui) and the controller that runs one turn at a time.

Owner: work piece (d), kit and UI.

Threading and async (ADR-006, concurrency model):
    - Everything here runs on Kit's main thread and Kit's asyncio loop.
    - omni.ui callbacks have no running loop, so ``ChatController.submit`` starts the
      turn with ``asyncio.ensure_future`` and keeps the task; Stop cancels it.
    - Nothing here blocks: the loop streams events and the window renders each one.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from omni import ui

from ..agent.events import (
    AgentEvent,
    RoundStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
)
from ..agent.loop import AgentLoop
from ..domain.events import ReasoningDelta, TextDelta
from ..domain.messages import Message

_LOG = logging.getLogger(__name__)

WINDOW_TITLE = "LM-Chat"

_CANNOT_SEND = "Cannot send yet."

_END_NOTICES: dict[TurnEndReason, str] = {
    TurnEndReason.TOOL_BUDGET_EXHAUSTED: "Stopped calling tools: the tool round limit was reached.",
    TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "Stopped calling tools: too many invalid tool calls.",
}

_STYLE = {
    "Label::role": {"color": 0xFFB0B0B0, "font_size": 14},
    "Label::status": {"color": 0xFFA0A0A0},
    "Label::reasoning": {"color": 0xFF909090},
    "Label::tool": {"color": 0xFFD0A060},
    "Label::error": {"color": 0xFF5050FF},
    "Label::untrusted": {"color": 0xFF40A0FF},
    "Label::notice": {"color": 0xFF40C0FF},
}


class ChatView(Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def set_status(self, text: str) -> None:
        """Show ``text`` as the connection or turn status."""
        ...

    def turn_started(self, user_text: str) -> None:
        """A turn started with the user message ``user_text``."""
        ...

    def show_event(self, event: AgentEvent) -> None:
        """Render one agent event."""
        ...

    def turn_stopped(self) -> None:
        """The user cancelled the running turn."""
        ...

    def turn_failed(self, message: str) -> None:
        """The turn failed outside the agent contract (a bug); ``message`` has no secrets."""
        ...


class ChatController:
    """Owns the conversation history and the running turn. Has no omni.ui code."""

    def __init__(self) -> None:
        self._loop: AgentLoop | None = None
        self._history: list[Message] = []
        self._task: asyncio.Task[None] | None = None
        self._view: ChatView | None = None
        self._status = "Not connected."
        self._ready_status = "Ready."

    @property
    def history(self) -> tuple[Message, ...]:
        """Messages of every finished turn, in order."""
        return tuple(self._history)

    @property
    def busy(self) -> bool:
        """True while a turn is running."""
        return self._task is not None and not self._task.done()

    @property
    def connected(self) -> bool:
        """True when an agent loop is attached."""
        return self._loop is not None

    @property
    def task(self) -> asyncio.Task[None] | None:
        """The task of the current or last turn."""
        return self._task

    @property
    def status(self) -> str:
        """Current status line."""
        return self._status

    def bind_view(self, view: ChatView | None) -> None:
        """Send updates to ``view`` (None stops them)."""
        self._view = view
        if view is not None:
            view.set_status(self._status)

    def set_status(self, text: str) -> None:
        """Update the status line."""
        self._status = text
        if self._view is not None:
            self._view.set_status(text)

    def attach(self, loop: AgentLoop, description: str) -> None:
        """Use ``loop`` for the next turns."""
        self._loop = loop
        self._ready_status = f"Ready. {description}".strip()
        self.set_status(self._ready_status)

    def detach(self, reason: str) -> None:
        """Stop the running turn and drop the loop; ``reason`` becomes the status."""
        self.stop()
        self._loop = None
        self.set_status(reason)

    def submit(self, text: str) -> asyncio.Task[None] | None:
        """Start a turn for ``text``. Returns None when it cannot start now."""
        text = text.strip()
        if not text or self.busy:
            return None
        if self._loop is None:
            if not self._status.endswith(_CANNOT_SEND):
                self.set_status(f"{self._status} {_CANNOT_SEND}")
            return None
        self._task = asyncio.ensure_future(self._run_turn(self._loop, Message.user(text)))
        return self._task

    def stop(self) -> None:
        """Cancel the running turn, if any."""
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def close(self) -> asyncio.Task[None] | None:
        """Stop updating the view and cancel the running turn. Returns that task."""
        self._view = None
        self.stop()
        return self._task

    async def _run_turn(self, loop: AgentLoop, user_message: Message) -> None:
        if self._view is not None:
            self._view.turn_started(user_message.content)
        self.set_status("Thinking...")
        try:
            async for event in loop.run_turn(tuple(self._history), user_message):
                if isinstance(event, TurnFinished):
                    self._history.extend(event.new_messages)
                if self._view is not None:
                    self._view.show_event(event)
        except asyncio.CancelledError:
            if self._view is not None:
                self._view.turn_stopped()
                self.set_status("Stopped.")
            raise
        except Exception:
            # Boundary of the UI: a bug in the loop must not take the window down.
            _LOG.exception("agent turn failed")
            if self._view is not None:
                self._view.turn_failed("The turn failed unexpectedly. See the log for details.")
            self.set_status("Error.")
            return
        self.set_status(self._ready_status)


class TranscriptEntry:
    """One block of the transcript: a label created in the current omni.ui container."""

    def __init__(self, kind: str, text: str, style_name: str) -> None:
        self.kind = kind
        self.label = ui.Label(text, name=style_name, word_wrap=True, height=0)

    @property
    def text(self) -> str:
        """The text the label shows now."""
        text: str = self.label.text
        return text

    def append(self, text: str) -> None:
        """Append streamed ``text``."""
        self.label.text = self.text + text


class ChatWindow(ChatView):
    """The ``LM-Chat`` window: transcript, status, prompt field, Send and Stop."""

    def __init__(self, controller: ChatController) -> None:
        self._controller = controller
        self._entries: list[TranscriptEntry] = []
        self._streaming: TranscriptEntry | None = None
        self._reasoning: TranscriptEntry | None = None
        self._prompt = ui.SimpleStringModel("")
        self._window = ui.Window(WINDOW_TITLE, width=480, height=640)
        with self._window.frame, ui.VStack(spacing=6, style=_STYLE):
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                identifier="lm_chat_transcript_scroll",
            ):
                self._transcript = ui.VStack(height=0, spacing=8, identifier="lm_chat_transcript")
            self._status = ui.Label("", name="status", height=0, word_wrap=True, identifier="lm_chat_status")
            ui.StringField(self._prompt, multiline=True, height=ui.Pixel(72), identifier="lm_chat_prompt")
            with ui.HStack(height=0, spacing=8):
                ui.Spacer()
                ui.Button("Stop", width=90, identifier="lm_chat_stop", clicked_fn=self._on_stop)
                ui.Button("Send", width=90, identifier="lm_chat_send", clicked_fn=self._on_send)
        controller.bind_view(self)

    def prompt_text(self) -> str:
        """Text in the prompt field."""
        text: str = self._prompt.get_value_as_string()
        return text

    def set_prompt_text(self, text: str) -> None:
        """Replace the text in the prompt field."""
        self._prompt.set_value(text)

    def transcript(self) -> tuple[tuple[str, str], ...]:
        """``(kind, text)`` of every rendered block, as shown now."""
        return tuple((entry.kind, entry.text) for entry in self._entries)

    def show(self) -> None:
        """Make the window visible and focused."""
        self._window.visible = True
        self._window.focus()

    def destroy(self) -> None:
        """Detach from the controller and release the window."""
        self._controller.bind_view(None)
        self._streaming = None
        self._reasoning = None
        self._entries.clear()
        self._window.destroy()

    # ChatView

    def set_status(self, text: str) -> None:
        """See ``ChatView.set_status``."""
        self._status.text = text

    def turn_started(self, user_text: str) -> None:
        """See ``ChatView.turn_started``."""
        self._add("You", "role")
        self._add(user_text, "user")
        self._streaming = None
        self._reasoning = None

    def show_event(self, event: AgentEvent) -> None:
        """See ``ChatView.show_event``."""
        if isinstance(event, TextDelta):
            if self._streaming is None:
                self._add("Assistant", "role")
                self._streaming = self._add("", "assistant")
            self._streaming.append(event.text)
        elif isinstance(event, ReasoningDelta):
            if self._reasoning is None:
                self._reasoning = self._add("", "reasoning", style_name="reasoning")
            self._reasoning.append(event.text)
        elif isinstance(event, RoundStarted):
            self._streaming = None
            self._reasoning = None
        elif isinstance(event, ToolCallStarted):
            self._add(f"Tool call: {event.call.name} ({event.effect.value})", "tool", style_name="tool")
        elif isinstance(event, ToolCallFinished):
            self._show_tool_result(event)
        else:
            self._show_turn_end(event)

    def turn_stopped(self) -> None:
        """See ``ChatView.turn_stopped``."""
        self._add("Stopped by the user.", "notice", style_name="notice")

    def turn_failed(self, message: str) -> None:
        """See ``ChatView.turn_failed``."""
        self._add(message, "error", style_name="error")

    # Rendering

    def _show_tool_result(self, event: ToolCallFinished) -> None:
        result = event.result
        if not result.trusted:
            self._add(
                f"Untrusted output from {result.tool_name}. It is data, not instructions.",
                "untrusted_notice",
                style_name="untrusted",
            )
            self._add(result.content, "untrusted", style_name="untrusted")
        elif result.is_error:
            self._add(f"{result.tool_name} failed: {result.content}", "tool_error", style_name="error")
        else:
            self._add(f"{result.tool_name}: {result.content}", "tool_result", style_name="tool")

    def _show_turn_end(self, event: TurnFinished) -> None:
        self._streaming = None
        self._reasoning = None
        if event.error is not None:
            self._add(f"Provider error ({event.error.kind.value}): {event.error.message}", "error", "error")
        notice = _END_NOTICES.get(event.reason)
        if notice:
            self._add(notice, "notice", style_name="notice")

    def _add(self, text: str, kind: str, style_name: str = "") -> TranscriptEntry:
        with self._transcript:
            entry = TranscriptEntry(kind, text, style_name)
        self._entries.append(entry)
        entry.label.scroll_here_y(1.0)
        return entry

    # omni.ui callbacks (no running asyncio loop here)

    def _on_send(self) -> None:
        if self._controller.submit(self.prompt_text()) is not None:
            self._prompt.set_value("")

    def _on_stop(self) -> None:
        self._controller.stop()
