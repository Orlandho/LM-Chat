# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The record of what the agent did, for whoever reads the log of a server (LMCHAT-106). Kit-free.

``ActivityRecord`` writes one line for each tool call that the model asked for, and one for each turn,
through Python's ``logging``, in the logger ``ACTIVITY_LOGGER``. In Kit that is Kit's log. The level is
info, or warning if the turn failed. Nothing is sent anywhere.

It sees them from three places, which ``app.compose`` puts around the agent loop:

- ``on_call`` hears from ``ToolExecutor`` how each call ended and who or what decided about it;
- ``watch_provider`` adds up the tokens of each request, also of one that is sent again;
- ``watch_loop`` sees where a turn starts and ends, and the calls that the loop refused without giving
  them to the executor. Those of an answer to a request that offered no tool have no line: the loop drops
  them, and logs that itself.

One record is for one loop, which runs one turn at a time, as the hosts do.

The calls of other AIs, through the MCP server for the open stage (``app.live``), have a record of their own
with ``on_call`` alone. They belong to no turn, and ``asked_by`` in each line tells them apart.

A line is a JSON object (``ActivityLog.JSON``), or ``name=value`` pairs (``ActivityLog.TEXT``, where ``-``
is JSON's null). The fields, which scripts can rely on, are in ``docs/CONFIGURATION.md``.

What a line can hold
    Names that this program chose, numbers and times. So by default it has the kind of an error and not
    its text, and the name of a tool only if it was offered: the model can write anything as a name.
    The effect of a tool is the one that it declares. With ``ran``, it says that the call may have changed
    something, not that it did.

    ``detail`` adds the texts of errors, which come from outside and can quote the conversation or the
    stage. Such a text is cut and stays on one line, with hidden characters as escapes.

    Every key that the settings hold or name (``known_secrets``) is replaced in every value that is not
    one of ours, with or without ``detail``.

A record that cannot be written costs one warning and never the turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime
from itertools import count
from urllib.parse import quote
from urllib.request import getproxies_environment

from ..agent.approval import DecidedBy
from ..agent.events import AgentEvent, ToolCallFinished, TurnEndReason, TurnFinished
from ..agent.loop import AgentLoop
from ..agent.tool_executor import CallObserver, CallReport
from ..domain.events import Done, StreamError, StreamEvent, Usage
from ..domain.messages import Message
from ..domain.redaction import SHORTEST, named_secrets, redact, url_secrets
from ..domain.tools import ToolEffect
from ..domain.values import JsonObject, JsonValue
from ..providers.base import ChatProvider, ChatRequest, ModelInfo
from ..tools._text import reveal_hidden
from .settings import ActivityLog, AppSettings

ACTIVITY_LOGGER = "orlandodorival.lm_chat.activity"

_LOG = logging.getLogger(__name__)
_ACTIVITY = logging.getLogger(ACTIVITY_LOGGER)

FAILED = "failed"
"""The ``outcome`` of a turn that a bug ended. The others are ``TurnEndReason``."""
OTHER_AI = "other_ai"
"""``asked_by`` in the lines of a call that did not come from the model of the chat."""
NOT_EXECUTED = "not_executed"
"""The ``outcome`` of a call that the loop refused: too many in one answer, or the answer was cut."""

_MAX_TEXT = 300
_PLAIN_VALUE = re.compile(r"[^\s\"=\\]+")
_TURN_NUMBERS = count(1)  # one count for the process: a new connection does not start it again


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _rfc3339(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def flat_line(text: str) -> str:
    """``text`` of an unknown origin on one line, with hidden characters as escapes."""
    return " ".join(reveal_hidden(text.replace("\r", "\n")).split())


def short_line(text: str) -> str:
    """``flat_line``, cut."""
    flat = flat_line(text)
    return flat if len(flat) <= _MAX_TEXT else flat[: _MAX_TEXT - 3] + "..."


def known_secrets(settings: AppSettings, environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Every value that can be a key in ``settings`` and in the variables that they name.

    Those of the profiles that are not in use too, of the MCP servers and of the proxy. Each also as
    JSON and an address write it, because an error can quote it so.
    """
    env = os.environ if environ is None else environ
    found: list[str] = []
    for profile in settings.profiles:
        config = profile.config
        found += [config.api_key, *(env.get(name, "").strip() for name in profile.api_key_env)]
        found += [] if profile.saved_key is None else [profile.saved_key.key]
        found += (*named_secrets(config.extra_headers), *url_secrets(config.base_url))
    for server in settings.mcp_servers:
        found += server.secrets
    for address in getproxies_environment().values():
        found += url_secrets(address if "://" in address else f"//{address}")
    forms = (
        form for key in found for form in (key, json.dumps(key)[1:-1], quote(key, safe="", errors="replace"))
    )
    return tuple(dict.fromkeys(form for form in forms if len(form) >= SHORTEST))


class _Turn:
    """What is known of a turn while it runs."""

    def __init__(self, started: datetime, start: float) -> None:
        self.started = started
        self.start = start
        self.number = next(_TURN_NUMBERS)
        self.calls = 0
        self.requests = 0
        self.requests_without_tokens = 0
        self.input_tokens: int | None = None  # None until a request says it: it is not known, and not 0
        self.output_tokens: int | None = None
        self.finished: TurnFinished | None = None
        self.broken_by: tuple[str, str] | None = None  # the kind and the text of an exception
        self.stopped = False

    def add(self, usage: Usage | None) -> None:
        """Count the tokens of one request, if they are known."""
        used = usage or Usage()
        if used.input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + used.input_tokens
        if used.output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + used.output_tokens
        if used.input_tokens is None or used.output_tokens is None:
            self.requests_without_tokens += 1

    def end_with(self, exc: BaseException) -> None:
        """Note the exception that ended the turn: the host stopped it, or there is a bug."""
        if isinstance(exc, asyncio.CancelledError | GeneratorExit):
            self.stopped = True
        else:
            self.broken_by = (type(exc).__name__, str(exc))


class ActivityRecord:
    """Writes the lines (see the module docstring). With ``ActivityLog.OFF`` it is not there at all."""

    def __init__(
        self,
        style: ActivityLog,
        *,
        model: str = "",
        detail: bool = False,
        secrets: Sequence[str] = (),
        asked_by: str = "",
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        """``clock`` measures how long a turn takes, and ``now`` says when something happened.

        ``asked_by`` is a field of each line of a call, if it is not empty.
        """
        self._style = style
        self._model = model
        self._detail = detail
        self._secrets = tuple(secrets)
        self._asked_by = asked_by
        self._clock = clock
        self._now = now
        self._turn: _Turn | None = None
        self._offered: dict[str, ToolEffect] = {}
        self._reported = False  # whether the executor told of the call that the loop ends next

    # ------------------------------------------------------------------ what compose uses

    @property
    def on_call(self) -> CallObserver | None:
        """The observer for ``ToolExecutor``. It works without a turn too: then ``turn`` is null."""
        return None if self._style is ActivityLog.OFF else self._call_ended

    def watch_provider(self, provider: ChatProvider) -> ChatProvider:
        """``provider``, for the loop, with its requests counted. The host still closes ``provider``."""
        return provider if self._style is ActivityLog.OFF else _WatchedProvider(provider, self)

    def watch_loop(self, loop: AgentLoop) -> AgentLoop:
        """``loop``, with a line for each of its turns."""
        return loop if self._style is ActivityLog.OFF else _WatchedLoop(loop, self)

    # ------------------------------------------------------------------ what is heard

    def request_sent(self, request: ChatRequest) -> _Turn | None:
        """A request goes to the model. Returns the turn that it belongs to."""
        self._offered = {spec.name: spec.effect for spec in (*request.tools, *request.closed_tools)}
        if self._turn is not None:
            self._turn.requests += 1
        return self._turn

    def turn_started(self) -> _Turn:
        """A turn starts now."""
        self._turn = turn = _Turn(self._now(), self._clock())
        self._reported = False
        return turn

    def event(self, turn: _Turn, event: AgentEvent) -> None:
        """The loop said ``event``."""
        if isinstance(event, TurnFinished):
            turn.finished = event
        elif isinstance(event, ToolCallFinished):
            reported, self._reported = self._reported, False
            if not reported:
                name = event.result.tool_name
                self._safely(lambda: self._write_call(name, self._offered.get(name), NOT_EXECUTED))

    def _call_ended(self, report: CallReport) -> None:
        self._reported = True
        outcome = report.outcome
        self._write_call(outcome.call.name, outcome.effect, outcome.kind.value, report)

    def _write_call(
        self, name: str, effect: ToolEffect | None, outcome: str, report: CallReport | None = None
    ) -> None:
        turn = self._turn
        if turn is not None:
            turn.calls += 1
        error = None if report is None else report.outcome.error
        run_s = None if report is None else report.run_s
        fields: JsonObject = {
            "turn": None if turn is None else turn.number,
            "tool": self._outside(name) if effect is not None or self._detail else None,
            "effect": None if effect is None else effect.value,
            "outcome": outcome,
            "ran": report is not None and report.outcome.ran,
            "decided_by": (DecidedBy.NOT_ASKED if report is None else report.decided_by).value,
            "run_s": None if run_s is None else round(run_s, 3),
            "error": None if error is None else type(error).__name__,
        }
        if self._asked_by:
            fields["asked_by"] = self._asked_by
        if self._detail:
            fields["error_text"] = None if error is None else self._outside(str(error))
        self._write(logging.INFO, "tool", fields)

    def turn_ended(self, turn: _Turn) -> None:
        """Write the line of ``turn``, however it ended.

        A host can drop a turn without closing it. Python closes it then, maybe when the next one runs.
        """
        if self._turn is turn:
            self._turn = None
        self._safely(lambda: self._write_turn(turn))

    def _write_turn(self, turn: _Turn) -> None:
        finished = turn.finished
        if finished is not None:
            outcome = finished.reason.value
        else:
            outcome = TurnEndReason.STOPPED.value if turn.stopped else FAILED
        failure = None if finished is None else finished.error
        kind, text = turn.broken_by or (None, None)
        if failure is not None:
            kind, text = failure.kind.value, failure.message
        fields: JsonObject = {
            "turn": turn.number,
            "outcome": outcome,
            "started": _rfc3339(turn.started),
            "duration_s": round(self._clock() - turn.start, 3),
            "model": self._outside(self._model),
            "requests": turn.requests,
            "input_tokens": turn.input_tokens,
            "output_tokens": turn.output_tokens,
            "requests_without_tokens": turn.requests_without_tokens,
            "tool_calls": turn.calls,
            "no_answer": finished is not None and finished.no_answer,
            "cut_by": None if finished is None or finished.cut_by is None else finished.cut_by.value,
            "error": kind,
            "http_status": None if failure is None else failure.status,
        }
        if self._detail:
            fields["error_text"] = None if text is None else self._outside(text)
        failed = outcome in (FAILED, TurnEndReason.PROVIDER_ERROR.value)
        self._write(logging.WARNING if failed else logging.INFO, "turn", fields)

    # ------------------------------------------------------------------ the line

    def _safely(self, write: Callable[[], None]) -> None:
        """``write``, whose failure must not end the turn. ``ToolExecutor`` does the same for ``on_call``."""
        try:
            write()
        except Exception as exc:
            with contextlib.suppress(Exception):  # what fails can be the log itself
                _LOG.warning("what the agent did could not be recorded: %s", type(exc).__name__)

    def _outside(self, text: str) -> str:
        """A ``text`` that is not one of ours. Keys go first: cutting one would leave its start."""
        return short_line(redact(text, self._secrets))

    def _write(self, level: int, kind: str, fields: JsonObject) -> None:
        if self._style is ActivityLog.JSON:
            line = json.dumps({"type": kind, "time": _rfc3339(self._now()), **fields})
        else:
            pairs = " ".join(f"{name}={_shown(value)}" for name, value in fields.items())
            line = f"LM-Chat {kind}: {pairs}"
        _ACTIVITY.log(level, "%s", line)


def _shown(value: JsonValue) -> str:
    """``value`` for a line of text, in quotes if it could be taken for more than one."""
    if value is None:
        return "-"
    if isinstance(value, str) and _PLAIN_VALUE.fullmatch(value) and value != "-":
        return value
    return json.dumps(value, ensure_ascii=False)


class _WatchedProvider(ChatProvider):
    """Passes everything on, and counts the requests of the loop and their tokens."""

    def __init__(self, provider: ChatProvider, record: ActivityRecord) -> None:
        self._provider = provider
        self._record = record

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        turn = self._record.request_sent(request)
        events = self._provider.stream(request)
        return events if turn is None else self._count(events, turn)

    async def _count(
        self, events: AsyncIterator[StreamEvent], turn: _Turn
    ) -> AsyncGenerator[StreamEvent, None]:
        usage: Usage | None = None
        try:
            async for event in events:
                if isinstance(event, Done | StreamError):
                    usage = event.usage
                yield event
        finally:
            turn.add(usage)
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        return await self._provider.list_models()

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``."""
        return await self._provider.context_window(model)

    def assumed_window(self) -> int:
        """See ``ChatProvider.assumed_window``."""
        return self._provider.assumed_window()

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._provider.aclose()


class _WatchedLoop(AgentLoop):
    """Passes every event on, and has a line written when the turn ends, in whatever way."""

    def __init__(self, loop: AgentLoop, record: ActivityRecord) -> None:
        self._loop = loop
        self._record = record

    def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        """See ``AgentLoop.run_turn``."""
        return self._watch(self._loop.run_turn(history, user_message))

    async def _watch(self, events: AsyncIterator[AgentEvent]) -> AsyncGenerator[AgentEvent, None]:
        turn = self._record.turn_started()
        try:
            async for event in events:
                self._record.event(turn, event)
                yield event
        except BaseException as exc:  # a cancellation too, and a host that asks for no more events
            turn.end_with(exc)
            raise
        finally:
            try:
                if isinstance(events, AsyncGenerator):
                    await events.aclose()
            finally:
                self._record.turn_ended(turn)
