# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the CLI prints: readable text, or one JSON object per line (``--json``).

Text output: assistant text streams to ``out`` as it arrives, with one line per tool
call that runs (``->``) and per result (``<-``; a denied or invalid call has only its
result); notices (saving, undo, errors) go to ``err``.

JSON output (``JsonOutput``) writes only JSON lines to ``out``, one per event, so a
script can follow a turn. Every object has a ``type``:

- ``session``: ``stage``, ``agent`` (``"<profile>: <model>"``), ``model``, ``tools``,
  ``approvals`` (``ask``, ``approve-writes`` or ``deny-all``), ``approvals_from`` (``option``, or
  ``settings`` for ``stage_changes`` of the settings file, whose ``approve-writes`` approves less),
  ``interactive``;
- ``round_started``: ``index``, ``final_synthesis``;
- ``retry_scheduled``: ``retry``, ``max_retries``, ``delay_s`` and ``error`` (as in
  ``turn_finished``): the request failed before any output and is sent again after the wait;
- ``temperature_left_out``: ``model`` and ``temperature``: the model does not take the temperature of the
  settings, so the request is sent again without it, and so are the later ones;
- ``another_model_answered``: ``model``, which the settings name, and ``answered``, which the server used
  in its place. LM Studio does that when it has another one loaded;
- ``history_shortened``: ``step`` and ``error`` (as above): the request did not fit the
  model's context window and is sent again with the earlier turns as an outline (``step`` 1),
  or also with long tool results of this turn cut (2). The later requests of the turn too.
  ``error`` is null when no request failed: an earlier answer had filled the window. With
  ``results`` and ``turns``, the conversation got long and no request failed either: that many old
  tool results go without their text, and that many of the oldest turns as an outline;
- ``text_delta`` and ``reasoning_delta``: ``text``;
- ``approval``: ``call_id``, ``tool``, ``effect``, ``decision`` (``approved`` or
  ``denied``) and ``source`` (``user``, ``policy``, which is what ``approvals`` says, ``session``
  or ``no_terminal``). One
  object is one decision: a repeat of a call the user denied in the same turn is refused
  without a new one, so it has no ``approval``, only its ``tool_call_finished``;
- ``tool_call_started``: ``call_id``, ``tool``, ``effect``, ``arguments`` (the raw JSON
  text the model sent); only for calls that passed validation and approval;
- ``tool_call_finished``: ``call_id``, ``tool``, ``is_error``, ``trusted``, ``content``;
  for every call, denied and invalid ones included;
- ``turn_finished``: ``reason``, ``answer`` (the last assistant text; blank with the reason
  ``completed`` when the model ended the turn without a final answer), ``raw_answer``
  (null; when the model gave no answer, the text it ended with, and then ``answer`` is
  empty), ``cut_by`` (null; why ``answer`` is incomplete: ``output_limit``,
  ``content_filter`` or ``context_window``), ``error`` (null, or ``kind``, ``message``,
  ``status``). A turn that Ctrl-C cancelled has one, with the reason ``stopped`` and before
  ``cancelled``, only if a call that can change something had started;
- ``status``, for ``/status``: ``connection`` (``connected``, ``not_connected``, ``no_model`` when the
  server answers and does not have the model, or ``unknown``), ``why`` (what is wrong, or empty),
  ``model``, ``mcp_servers`` (an object: the name of each one, and whether it runs), ``turn_running``,
  ``unsaved_changes`` and ``message``, the same for a person. While an MCP server is still starting,
  ``mcp_servers_starting`` has its name;
- notices: ``cancelled``, ``undo``, ``saved``, ``not_saved``, ``settings``, ``not_sent``, ``error``,
  ``info``, ``model``, each with a ``message`` and sometimes a ``path``. ``model`` comes before the first
  message if the server of the model is off, or may not have it, and once in a turn if the model sends
  nothing for a while. ``not_saved`` has ``changes`` too, how many
  are lost, when the session was stopped before its end (SIGTERM, SIGHUP, a second Ctrl-C). ``settings``
  comes before a turn when the settings changed: what counts now, and what waits for the next start.
  ``not_sent`` has the ``text`` of a message whose turn did not start, because the new settings gave no
  connection or Ctrl-C ended the wait for it.

Strings are escaped to ASCII, so the stream is safe on any console encoding.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Protocol, TextIO

from ..agent.approval import ApprovalDecision, ApprovalRequest
from ..agent.events import (
    LONGEST_ANSWER,
    AgentEvent,
    AnotherModelAnswered,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    TemperatureLeftOut,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
    another_model_text,
    answer_notice,
    left_out_text,
    retry_text,
    shortened_text,
)
from ..domain.errors import ProviderErrorKind
from ..domain.events import ReasoningDelta, StreamError, TextDelta
from ..domain.messages import ToolResult
from ..domain.values import JsonObject, JsonValue
from .session import answer_text, last_text
from .terminal import clean, short


class EventSink(Protocol):
    """Receives everything the CLI reports while a session runs."""

    def handle(self, event: AgentEvent) -> None:
        """Report one agent event."""
        ...

    def approval(self, request: ApprovalRequest, decision: ApprovalDecision, source: str) -> None:
        """Report an approval decision (``TerminalApprovalGate`` ``on_decision``)."""
        ...

    def notice(self, kind: str, message: str, **data: JsonValue) -> None:
        """Report a status message of the host (saving, undo, errors)."""
        ...


def _result_line(result: ToolResult) -> str:
    status = "error" if result.is_error else "ok"
    body = short(result.content) if result.trusted else f"untrusted output, {len(result.content)} characters"
    return f"<- {clean(result.tool_name)} {status}: {body}"


_END_NOTES: dict[TurnEndReason, str] = {
    TurnEndReason.TOOL_BUDGET_EXHAUSTED: "[turn ended: tool round budget reached (--max-rounds)]",
    TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "[turn ended: too many invalid tool calls]",
}


class TextOutput(EventSink):
    """Readable output: the conversation to ``out``, notices and provider errors to ``err``.

    Reasoning deltas are not shown. Approval decisions are not repeated here: the
    approval gate prints them as it decides.
    """

    def __init__(self, out: TextIO, err: TextIO) -> None:
        self._out = out
        self._err = err
        self.explain: Callable[[StreamError], str] | None = None
        """Says in one sentence what an error of the model's server means. ``cli.main`` sets it."""
        self._mid_line = False
        self._after_cr = False

    def handle(self, event: AgentEvent) -> None:
        """See ``EventSink.handle``."""
        match event:
            case TextDelta(text=text):
                # A CRLF split between two deltas is one line break.
                part = text[1:] if self._after_cr and text.startswith("\n") else text
                self._after_cr = text.endswith("\r")
                self._write(clean(part, emoji=True))
            case ToolCallStarted(call=call, effect=effect):
                self._line(f"-> {clean(call.name)} [{effect.value}] {short(call.arguments_json)}")
            case ToolCallFinished(result=result):
                self._line(_result_line(result))
            case RoundStarted(final_synthesis=True):
                self._line("[budget reached: asking for a final answer without tools]")
            case RetryScheduled():
                self.notice("retry", f"[{retry_text(event)}]")
            case TemperatureLeftOut():
                self.notice("temperature", f"[{left_out_text(event)}]")
            case AnotherModelAnswered():
                self.notice("another_model", f"[{another_model_text(event)}]")
            case HistoryShortened():
                self.notice("shortened", f"[{shortened_text(event)}]")
            case TurnFinished():
                self._finish(event)
            case _:
                pass

    def approval(self, request: ApprovalRequest, decision: ApprovalDecision, source: str) -> None:
        """See ``EventSink.approval``; the gate has already printed the decision."""

    def notice(self, kind: str, message: str, **data: JsonValue) -> None:
        """See ``EventSink.notice``: ``message`` on its own line on ``err``."""
        del kind, data
        self._end_line()
        self._err.write(clean(message) + "\n")
        self._err.flush()

    def _finish(self, event: TurnFinished) -> None:
        self._end_line()
        if missing := answer_notice(event):
            self._line(f"[{missing}]")
        note = _END_NOTES.get(event.reason)
        if note is not None:
            self._line(note)
        if event.error is not None:
            if self.explain is not None:
                self._err.write(f"{clean(self.explain(event.error))}\n")
            self._err.write(f"[provider error ({event.error.kind.value}): {clean(event.error.message)}]\n")
            if event.error.kind is ProviderErrorKind.OUTPUT_LIMIT:
                self._err.write(f"[You can change that limit with {LONGEST_ANSWER}.]\n")
            self._err.flush()

    def _write(self, text: str) -> None:
        if not text:
            return
        self._out.write(text)
        self._out.flush()
        self._mid_line = not text.endswith("\n")

    def _end_line(self) -> None:
        if self._mid_line:
            self._write("\n")

    def _line(self, text: str) -> None:
        self._end_line()
        self._write(text + "\n")


def _error_json(error: StreamError) -> JsonObject:
    return {"kind": error.kind.value, "message": error.message, "status": error.status}


def _turn_json(event: TurnFinished) -> JsonObject:
    return {
        "type": "turn_finished",
        "reason": event.reason.value,
        "answer": answer_text(event),
        "raw_answer": last_text(event) if event.no_answer else None,
        "cut_by": None if event.cut_by is None else event.cut_by.value,
        "error": None if event.error is None else _error_json(event.error),
    }


def event_json(event: AgentEvent) -> JsonObject:
    """The JSON object for ``event`` (see the module docstring)."""
    match event:
        case TextDelta(text=text):
            payload: JsonObject = {"type": "text_delta", "text": text}
        case ReasoningDelta(text=text):
            payload = {"type": "reasoning_delta", "text": text}
        case RoundStarted(index=index, final_synthesis=final):
            payload = {"type": "round_started", "index": index, "final_synthesis": final}
        case RetryScheduled(retry=retry, max_retries=max_retries, delay_s=delay_s, error=error):
            payload = {
                "type": "retry_scheduled",
                "retry": retry,
                "max_retries": max_retries,
                "delay_s": delay_s,
                "error": _error_json(error),
            }
        case TemperatureLeftOut(model=model, temperature=temperature):
            payload = {"type": "temperature_left_out", "model": model, "temperature": temperature}
        case AnotherModelAnswered(model=model, answered=answered):
            payload = {"type": "another_model_answered", "model": model, "answered": answered}
        case HistoryShortened(step=step, error=error, results=results, turns=turns):
            payload = {
                "type": "history_shortened",
                "step": step,
                "error": _error_json(error) if error is not None else None,
                **({"results": results, "turns": turns} if results or turns else {}),
            }
        case ToolCallStarted(call=call, effect=effect):
            payload = {
                "type": "tool_call_started",
                "call_id": call.id,
                "tool": call.name,
                "effect": effect.value,
                "arguments": call.arguments_json,
            }
        case ToolCallFinished(result=result):
            payload = {
                "type": "tool_call_finished",
                "call_id": result.call_id,
                "tool": result.tool_name,
                "is_error": result.is_error,
                "trusted": result.trusted,
                "content": result.content,
            }
        case TurnFinished():
            payload = _turn_json(event)
    return payload


class JsonOutput(EventSink):
    """One JSON object per line on ``out`` (see the module docstring)."""

    def __init__(self, out: TextIO) -> None:
        self._out = out

    def emit(self, payload: JsonObject) -> None:
        """Write ``payload`` as one line."""
        self._out.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self._out.flush()

    def handle(self, event: AgentEvent) -> None:
        """See ``EventSink.handle``."""
        self.emit(event_json(event))

    def approval(self, request: ApprovalRequest, decision: ApprovalDecision, source: str) -> None:
        """See ``EventSink.approval``."""
        self.emit(
            {
                "type": "approval",
                "call_id": request.call_id,
                "tool": request.tool_name,
                "effect": request.effect.value,
                "decision": "approved" if decision is ApprovalDecision.APPROVED else "denied",
                "source": source,
            }
        )

    def notice(self, kind: str, message: str, **data: JsonValue) -> None:
        """See ``EventSink.notice``."""
        self.emit({"type": kind, "message": message, **data})
