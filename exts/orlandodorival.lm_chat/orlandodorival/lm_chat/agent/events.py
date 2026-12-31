# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Events emitted by the agent loop to the UI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from ..domain.events import ReasoningDelta, StreamError, TextDelta
from ..domain.messages import CutBy, Message, Role, ToolCall, ToolResult
from ..domain.tools import ToolEffect
from ..tools._text import quote_line

_MAX_NAME = 80


class TurnEndReason(StrEnum):
    """Why a turn ended."""

    COMPLETED = "completed"
    TOOL_BUDGET_EXHAUSTED = "tool_budget_exhausted"
    REPAIR_BUDGET_EXHAUSTED = "repair_budget_exhausted"
    PROVIDER_ERROR = "provider_error"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class RoundStarted:
    """A provider request is starting. ``final_synthesis`` marks the tool-free last round."""

    index: int
    final_synthesis: bool = False


@dataclass(frozen=True, slots=True)
class RetryScheduled:
    """The request of this round failed with ``error`` before any output.

    It is sent again after ``delay_s`` seconds; this is retry ``retry`` of ``max_retries``.
    """

    retry: int
    max_retries: int
    delay_s: float
    error: StreamError


def retry_text(event: RetryScheduled) -> str:
    """What the hosts show for ``event``."""
    return (
        f"Provider error ({event.error.kind.value}): {event.error.message.rstrip('.')}. "
        f"Trying again in {event.delay_s:g} s ({event.retry} of {event.max_retries})."
    )


@dataclass(frozen=True, slots=True)
class TemperatureLeftOut:
    """``model`` refused the request of this round because of ``temperature``, which is in the settings.

    It is sent again without it, and so is every later request of the connection.
    """

    model: str
    temperature: float


def left_out_text(event: TemperatureLeftOut) -> str:
    """What the hosts show for ``event``."""
    model = quote_line(event.model, _MAX_NAME)
    return (
        f"The model {model} does not take the temperature of the settings, {event.temperature:g}, so it is "
        "not used."
    )


@dataclass(frozen=True, slots=True)
class AnotherModelAnswered:
    """The server used ``answered`` in place of ``model``, which the request asked for.

    LM Studio does, when it has one model loaded and not that one. It is told once for each ``answered``.
    """

    model: str
    answered: str


def another_model_text(event: AnotherModelAnswered) -> str:
    """What the hosts show for ``event``."""
    model, answered = (quote_line(name, _MAX_NAME) for name in (event.model, event.answered))
    return f"The server answered with the model {answered}, and not with {model}, which the settings name."


@dataclass(frozen=True, slots=True)
class HistoryShortened:
    """The request of this round did not fit the model's context window (``error``).

    It is sent again, shorter, and so is every later request of the turn. ``step`` 1: the
    earlier turns go as an outline. ``step`` 2: long tool results of this turn are cut too.
    The chat itself does not change. ``error`` None: the request goes shorter from the start,
    because an earlier answer of this conversation filled the window.

    ``results`` or ``turns`` not 0: the request was not sent yet. It would be over the limit of
    ``agent._budget``, so it goes, like the later ones, without the text of that many old tool
    results, and with that many of the oldest turns as an outline. ``step`` then only says in which
    form the rest already went, and ``error`` is None.
    """

    step: int
    error: StreamError | None = None
    results: int = 0
    turns: int = 0


def shortened_text(event: HistoryShortened) -> str:
    """What the hosts show for ``event``."""
    if event.results or event.turns:
        return _left_out_text(event)
    what = "the earlier turns" if event.step == 1 else "the earlier turns and long tool results"
    if event.error is None:
        return (
            f"This conversation filled the model's context window before. It goes with {what} "
            "shortened. The chat itself stays complete."
        )
    return (
        f"The conversation does not fit the model's context window. Trying again with {what} "
        "shortened. The chat itself stays complete."
    )


def _left_out_text(event: HistoryShortened) -> str:
    """The notice of a conversation that is shortened before it is too long for the model."""
    results, turns = event.results, event.turns
    parts: list[str] = []
    if turns:
        what = "its oldest turn" if turns == 1 else f"its {turns} oldest turns"
        parts.append(f"{what} as a short outline")
    if results == 1:
        parts.append("1 older tool result without its text")
    elif results:
        parts.append(f"{results} older tool results without their text")
    return (
        f"This conversation is getting long, so the model gets {' and '.join(parts)}. "
        "The chat itself stays complete."
    )


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    """A tool call passed validation (and approval, if needed) and is running."""

    call: ToolCall
    effect: ToolEffect


@dataclass(frozen=True, slots=True)
class ToolCallFinished:
    """A tool call produced a result (including errors and denials)."""

    result: ToolResult


@dataclass(frozen=True, slots=True)
class TurnFinished:
    """Last event of a turn.

    ``new_messages`` starts with the user message and holds every message of the
    turn in order. The caller appends it to the history; nothing else does.
    ``error`` is set only when ``reason`` is PROVIDER_ERROR. If the model refused the turn, or a
    content filter cut its last answer before any text, every message has ``Message.unsent``:
    it is kept for the reader only.
    STOPPED comes just before the ``CancelledError`` of a cancelled turn, and only if a call
    that can change something had started: ``new_messages`` tells the model about it.
    ``cut_by`` says why the last answer is incomplete; None when nothing says that it is. That message has
    it too, for a saved chat.
    ``no_answer`` is True when the turn ended without an error but its last message is no
    answer: only tool calls written as text, or nothing after a budget ran out. That
    message stays in ``new_messages`` as received; hosts show ``NO_ANSWER_TEXT`` with it.
    """

    reason: TurnEndReason
    new_messages: tuple[Message, ...]
    error: StreamError | None = None
    no_answer: bool = False
    cut_by: CutBy | None = None


NO_ANSWER_TEXT = (
    "The model gave no answer: its last message was empty, or only a tool call written as text, "
    "which was not run."
)
SILENT_END_TEXT = "The model ended the turn without a final answer."
UNSENT_TEXT = (
    "The model, or a content filter of its provider, declined this turn. You can still read it here, "
    "but it is not sent to the model again, because it could make the model decline your next messages "
    "too. If it keeps declining, start a new chat."
)
UNFINISHED_TEXT = (
    "This turn did not finish: it was stopped, LM Chat was closed, or the provider failed. What it had "
    "changed by then stays, unless you undid it."
)
LONGEST_ANSWER = '"Longest answer" on the tab Model of the settings (max_output_tokens in the settings file)'
"""Where the user can change the limit of one answer, in the window and without it."""
CUT_TEXTS = {
    CutBy.OUTPUT_LIMIT: (
        "The answer is incomplete: it reached the token limit for one answer, which you can change with "
        f"{LONGEST_ANSWER}."
    ),
    CutBy.CONTENT_FILTER: "The answer is incomplete: a content filter of the provider stopped it.",
    CutBy.CONTEXT_WINDOW: "The answer is incomplete: it filled the model's context window.",
}


HALFWAY_TEXT = (
    "A change failed halfway, and LM Chat could not take it back, so the stage may be partly changed. "
    "Look at it before you go on."
)
_ROLLBACK_FAILED = "rollback FAILED"
"""The tools that change the stage, and those that run Python on it, say this in their error."""
_MCP_TOOL = "mcp__"  # one of another program, which says what it wants


def halfway_text(result: ToolResult) -> str:
    """What a host shows after a call that failed and left something changed; else "".

    A failed call changes nothing, as a rule, so nobody would look at the stage after one (LMCHAT-167).
    """
    if not result.is_error or result.tool_name.startswith(_MCP_TOOL):
        return ""
    return HALFWAY_TEXT if _ROLLBACK_FAILED in result.content else ""


def answer_notice(event: TurnFinished) -> str | None:
    """What a host shows when the turn has no answer or a cut one, or was refused; else None.

    A model may end a turn with an empty message, usually after a tool result. The turn is
    COMPLETED and ``no_answer`` stays False, but the user would see nothing.
    """
    notices: list[str] = []
    if event.no_answer:
        notices.append(NO_ANSWER_TEXT)
    elif event.reason is TurnEndReason.COMPLETED and not event.new_messages[-1].content.strip():
        notices.append(SILENT_END_TEXT)
    if event.cut_by is not None:
        notices.append(CUT_TEXTS[event.cut_by])
    if any(message.unsent for message in event.new_messages):
        notices.append(UNSENT_TEXT)
    return " ".join(notices) or None


def saved_turn_notice(last: Message) -> str | None:
    """What a host shows under a turn of a saved chat that ends with ``last``; None if nothing is special.

    A turn that finished ends with an answer, which says if it was cut. One that was interrupted has a tool
    result or the user's own message at its end, so the file needs no mark, and chats saved before have it
    too.
    """
    notices: list[str] = []
    if last.cut_by is not None:
        notices.append(CUT_TEXTS[last.cut_by])
    if last.unsent:
        notices.append(UNSENT_TEXT)
    elif last.role is not Role.ASSISTANT:
        notices.append(UNFINISHED_TEXT)
    return " ".join(notices) or None


AgentEvent: TypeAlias = (
    TextDelta
    | ReasoningDelta
    | RoundStarted
    | RetryScheduled
    | TemperatureLeftOut
    | AnotherModelAnswered
    | HistoryShortened
    | ToolCallStarted
    | ToolCallFinished
    | TurnFinished
)
