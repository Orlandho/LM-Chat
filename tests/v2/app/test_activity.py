# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.activity``: the lines that tell what the agent did (LMCHAT-106).

The loop is the real one. The model is scripted, and the clock moves only when a test says so. The real
tools on a USD stage, and that no key gets into a line, are in ``security/``.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import json
import logging
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentEvent,
    AgentLoop,
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ApprovalRule,
    DecidedBy,
    ToolCallingAgentLoop,
    TurnFinished,
)
from orlandodorival.lm_chat.app.activity import ACTIVITY_LOGGER, ActivityRecord
from orlandodorival.lm_chat.app.compose import activity_record, build_services
from orlandodorival.lm_chat.app.settings import ActivityLog, AppSettings, ProviderProfile
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    Message,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolEffect,
    ToolExecutionError,
    Usage,
)
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.mcp import McpServerConfig
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..agent.fakes import FakeGate, FakeProvider, FakeTool, LoopClock, Script, text_round, tool_round

READ, WRITE, EXTERNAL = ToolEffect.READ, ToolEffect.WRITE, ToolEffect.EXTERNAL
LIMIT_S = 50.0


class Time:
    """The clocks of a record."""

    def __init__(self) -> None:
        self.passed = 0.0

    def clock(self) -> float:
        return 7000.0 + self.passed

    def now(self) -> datetime:
        return datetime(2026, 12, 24, 9, 0, 0, tzinfo=UTC) + timedelta(seconds=self.passed)


class Teller(FakeGate):
    """A gate that says that the user answered."""

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        decision = await super().request(request)
        request.tell(DecidedBy.USER)
        return decision


class Host:
    """A loop with a record around it, as ``app.compose`` builds them."""

    def __init__(
        self,
        scripts: Sequence[Script],
        tools: Sequence[Tool] = (),
        *,
        gate: ApprovalGate | None = None,
        style: ActivityLog = ActivityLog.JSON,
        detail: bool = False,
        budgets: AgentBudgets | None = None,
    ) -> None:
        self.time = Time()
        self.gate = gate or Teller()
        self.record = ActivityRecord(
            style, model="m-1", detail=detail, clock=self.time.clock, now=self.time.now
        )
        self.loop = self.record.watch_loop(
            ToolCallingAgentLoop(
                self.record.watch_provider(FakeProvider(*scripts)),
                tools,
                self.gate,
                None,
                AgentSettings("m-1", "p", budgets=budgets or AgentBudgets()),
                sleep=self._no_wait,
                on_call=self.record.on_call,
            )
        )

    async def _no_wait(self, delay_s: float) -> None:
        self.time.passed += delay_s

    async def turn(self, text: str = "my secret plan") -> list[AgentEvent]:
        return [event async for event in self.loop.run_turn((), Message.user(text))]


@pytest.fixture(autouse=True)
def log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO)
    return caplog


def text_lines(log: pytest.LogCaptureFixture) -> list[str]:
    """The lines of the record, each of which is one line indeed."""
    lines = [record.getMessage() for record in log.records if record.name == ACTIVITY_LOGGER]
    assert all(len(line.splitlines()) == 1 for line in lines)
    return lines


def lines_of(log: pytest.LogCaptureFixture) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The lines about calls, and those about turns, in JSON."""
    lines: list[dict[str, Any]] = [json.loads(line) for line in text_lines(log)]
    return [line for line in lines if line["type"] == "tool"], [
        line for line in lines if line["type"] == "turn"
    ]


def picked(line: dict[str, Any], *names: str) -> tuple[Any, ...]:
    return tuple(line[name] for name in names)


def ended(calls: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [picked(line, "tool", "outcome", "ran", "decided_by") for line in calls]


# The lines -----------------------------------------------------------------------------------


@pytest.mark.parametrize("style", [ActivityLog.JSON, ActivityLog.TEXT])
async def test_a_turn_with_two_tools_and_a_refusal_is_four_lines(
    style: ActivityLog, log: pytest.LogCaptureFixture
) -> None:
    """On a server: nobody at the window, and the rule that approves edits only.

    With the real tools and a real stage: ``security/test_no_window.py``.
    """
    provider = FakeProvider(
        tool_round(("c1", "look", '{"path": "/Box"}')),
        tool_round(("c2", "edit", '{"path": "/New"}'), ("c3", "mcp__files__write", '{"text": "a note"}')),
        text_round("One cube more. I could not write the note."),
    )
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
    services = await build_services(
        AppSettings(
            (ProviderProfile("P", config, default_model="m-1"),),
            "P",
            approval_without_window=ApprovalRule.APPROVE_WRITES,
            activity_log=style,
        ),
        approval=None,
        scene=None,
        provider_factory=lambda _config: provider,
        extra_tools=(FakeTool("look"), FakeTool("edit", WRITE), FakeTool("mcp__files__write", EXTERNAL)),
    )
    async for _ in services.loop.run_turn((), Message.user("Add a cube, my secret plan")):
        pass

    lines = text_lines(log)
    assert len(lines) == 4
    for private in ("secret plan", "Box", "New", "a note", "One cube more"):
        assert private not in "".join(lines)
    if style is ActivityLog.TEXT:
        expected = [
            "effect=read outcome=ok ran=true decided_by=not_needed",
            "effect=write outcome=ok ran=true decided_by=rule:approve-writes",
            "effect=external outcome=auto_denied ran=false decided_by=rule:approve-writes run_s=- error=-",
            "outcome=completed",
        ]
        assert all(part in line for part, line in zip(expected, lines, strict=True))
        return
    calls, (turn,) = lines_of(log)
    assert ended(calls) == [
        ("look", "ok", True, "not_needed"),
        ("edit", "ok", True, "rule:approve-writes"),
        ("mcp__files__write", "auto_denied", False, "rule:approve-writes"),
    ]
    assert [line["effect"] for line in calls] == ["read", "write", "external"]
    assert {line["turn"] for line in calls} == {turn["turn"]}
    assert picked(turn, "outcome", "model", "requests", "tool_calls") == ("completed", "m-1", 3, 3)
    assert json.loads(lines[-1]) == turn  # the turn ends after its calls


async def test_the_names_and_the_times_of_the_lines_do_not_change(log: pytest.LogCaptureFixture) -> None:
    """Scripts of the owner read them: a change here is a change for those."""
    host = Host([], [])

    class Slow(FakeTool):
        async def run(self, arguments: Any) -> str:  # noqa: ANN401
            host.time.passed += 2.5
            return await super().run(arguments)

    host = Host([tool_round(("c1", "slow", "{}")), text_round("Done.")], [Slow("slow", WRITE)])
    await host.turn()
    (call,), (turn,) = lines_of(log)
    assert isinstance(call.pop("run_s"), float)  # the clock of the executor is that of the event loop
    number = turn["turn"]
    assert call == {
        "type": "tool",
        "time": "2026-12-24T09:00:02.500Z",
        "turn": number,
        "tool": "slow",
        "effect": "write",
        "outcome": "ok",
        "ran": True,
        "decided_by": "user",
        "error": None,
    }
    assert turn == {
        "type": "turn",
        "time": "2026-12-24T09:00:02.500Z",
        "turn": number,
        "outcome": "completed",
        "started": "2026-12-24T09:00:00.000Z",
        "duration_s": 2.5,
        "model": "m-1",
        "requests": 2,
        "input_tokens": None,
        "output_tokens": None,
        "requests_without_tokens": 2,
        "tool_calls": 1,
        "no_answer": False,
        "cut_by": None,
        "error": None,
        "http_status": None,
    }


async def test_the_line_of_a_turn_as_text(log: pytest.LogCaptureFixture) -> None:
    used = Done(Message.assistant("Hi."), FinishReason.STOP, Usage(1200, 34))
    host = Host([[used]], style=ActivityLog.TEXT)
    await host.turn()
    (line,) = text_lines(log)
    number = line.split("turn=")[1].split()[0]
    assert line == (
        f"LM-Chat turn: turn={number} outcome=completed started=2026-12-24T09:00:00.000Z duration_s=0.0 "
        "model=m-1 requests=1 input_tokens=1200 output_tokens=34 requests_without_tokens=0 tool_calls=0 "
        "no_answer=false cut_by=- error=- http_status=-"
    )
    assert log.records[-1].levelno == logging.INFO


async def test_two_turns_are_told_apart(log: pytest.LogCaptureFixture) -> None:
    edit = tool_round(("c1", "t", "{}"))
    host = Host([edit, text_round("One."), edit, edit, text_round("Two.")], [FakeTool("t", READ)])
    await host.turn()
    host.time.passed = 60.0
    await host.turn()
    calls, (first, second) = lines_of(log)
    assert second["turn"] == first["turn"] + 1
    assert [line["turn"] for line in calls] == [first["turn"], second["turn"], second["turn"]]
    assert [turn["tool_calls"] for turn in (first, second)] == [1, 2]
    assert [turn["requests"] for turn in (first, second)] == [2, 3]
    assert second["started"] == "2026-12-24T09:01:00.000Z"


# Tokens --------------------------------------------------------------------------------------


def _used(events: Sequence[StreamEvent], usage: Usage | None) -> list[StreamEvent]:
    done = events[-1]
    assert isinstance(done, Done)
    return [*events[:-1], replace(done, usage=usage)]


@pytest.mark.parametrize(
    ("first", "second", "tokens", "without"),
    [
        (Usage(100, 10), Usage(150, 20), (250, 30), 0),
        (Usage(100, 10), None, (100, 10), 1),
        (Usage(100, None), Usage(None, 20), (100, 20), 2),
        (Usage(0, 0), Usage(0, 0), (0, 0), 0),
        (None, None, (None, None), 2),
    ],
)
async def test_tokens_add_up_and_what_is_not_known_is_not_zero(
    first: Usage | None,
    second: Usage | None,
    tokens: tuple[int | None, int | None],
    without: int,
    log: pytest.LogCaptureFixture,
) -> None:
    scripts = [_used(tool_round(("c1", "t", "{}")), first), _used(text_round("Done."), second)]
    await Host(scripts, [FakeTool("t", READ)]).turn()
    _, (turn,) = lines_of(log)
    assert picked(turn, "input_tokens", "output_tokens") == tokens
    assert picked(turn, "requests", "requests_without_tokens") == (2, without)


async def test_a_request_that_is_sent_again_counts_and_so_does_its_wait(
    log: pytest.LogCaptureFixture,
) -> None:
    busy = StreamError(ProviderErrorKind.RATE_LIMIT, "busy", 429, retryable=True, retry_after_s=30)
    await Host([[busy], _used(text_round("Hi."), Usage(5, 6))]).turn()
    _, (turn,) = lines_of(log)
    assert picked(turn, "outcome", "requests", "requests_without_tokens") == ("completed", 2, 1)
    assert picked(turn, "input_tokens", "duration_s", "error") == (5, 30.0, None)


# Turns and calls that go wrong ---------------------------------------------------------------


@pytest.mark.parametrize("detail", [False, True])
async def test_an_error_of_the_model_is_a_warning_with_its_kind(
    detail: bool, log: pytest.LogCaptureFixture
) -> None:
    text = "no such model.\n[Error] a line\r\n\x1b[2J of the \u202eserver " + "x" * 1000
    error = StreamError(ProviderErrorKind.NOT_FOUND, text, 404, usage=Usage(7, 0))
    await Host([[error]], detail=detail).turn()
    _, (turn,) = lines_of(log)
    assert log.records[-1].levelno == logging.WARNING
    assert picked(turn, "outcome", "error", "http_status") == ("provider_error", "not_found", 404)
    assert turn["input_tokens"] == 7
    if not detail:
        assert "error_text" not in turn
        assert "no such model" not in log.text
        return
    shown = turn["error_text"]
    assert shown.startswith("no such model. [Error] a line \\u001b[2J of the \\u202eserver xxx")
    assert len(shown) == 300
    assert shown.endswith("...")


async def test_a_key_that_the_cut_goes_through_leaves_no_part(log: pytest.LogCaptureFixture) -> None:
    key = "sk-fake-key-0123456789"
    record = ActivityRecord(ActivityLog.JSON, model=f"m-{key}", detail=True, secrets=(key,))
    provider = record.watch_provider(
        FakeProvider([StreamError(ProviderErrorKind.AUTH, "x" * 290 + key)]),
    )
    loop = record.watch_loop(ToolCallingAgentLoop(provider, [], FakeGate(), None, AgentSettings("m", "p")))
    async for _ in loop.run_turn((), Message.user("hi")):
        pass
    _, (turn,) = lines_of(log)
    assert turn["model"] == "m-[redacted]"
    assert turn["error_text"] == "x" * 290 + "[redacted]"


async def test_the_model_keeps_its_name_when_an_mcp_server_gets_it_too(log: pytest.LogCaptureFixture) -> None:
    """Any longer value of ``env`` counts as a key, and that one is not."""
    server = McpServerConfig("s", "s", env=(("MODEL", "qwen3-8b"), ("NOTES_ID", "note-0001")))
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
    settings = AppSettings((ProviderProfile("P", config),), "P", (server,), activity_detail=True)
    record = activity_record(settings, "qwen3-8b", ActivityLog.JSON, {})
    error = StreamError(ProviderErrorKind.NOT_FOUND, "no qwen3-8b for note-0001")
    provider = record.watch_provider(FakeProvider([error]))
    loop = record.watch_loop(ToolCallingAgentLoop(provider, [], FakeGate(), None, AgentSettings("m", "p")))
    async for _ in loop.run_turn((), Message.user("hi")):
        pass
    _, (turn,) = lines_of(log)
    assert picked(turn, "model", "error_text") == ("qwen3-8b", "no qwen3-8b for [redacted]")


async def _stop(host: Host, begun: asyncio.Event) -> list[AgentEvent]:
    events: list[AgentEvent] = []

    async def chat() -> None:
        async for event in host.loop.run_turn((), Message.user("hi")):
            events.append(event)

    task = asyncio.ensure_future(chat())
    await asyncio.wait_for(begun.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return events


def test_the_watched_provider_passes_every_method_on() -> None:
    """A method of the port with an answer of its own, like ``assumed_window``, would hide the real one."""
    port = {name for name, member in vars(ChatProvider).items() if callable(member) and name[0] != "_"}
    watched = type(ActivityRecord(ActivityLog.JSON).watch_provider(FakeProvider()))
    assert port >= {"stream", "context_window", "assumed_window"}
    assert port - set(vars(watched)) == set()


async def test_a_turn_stopped_while_a_tool_runs(log: pytest.LogCaptureFixture) -> None:
    tool = FakeTool("t", WRITE, sleep_s=60)
    host = Host([tool_round(("c1", "t", "{}"), ("c2", "t", '{"a": 1}'))], [tool])
    events = await _stop(host, tool.started)
    assert isinstance(events[-1], TurnFinished)  # the loop says it, and the record lets it through
    calls, (turn,) = lines_of(log)
    assert ended(calls) == [("t", "cancelled", True, "user")]  # the second one never started
    assert picked(turn, "outcome", "tool_calls", "error") == ("stopped", 1, None)
    assert log.records[-1].levelno == logging.INFO


async def test_a_turn_stopped_while_nobody_answers_or_the_model_thinks(log: pytest.LogCaptureFixture) -> None:
    gate, asked = FakeGate(), asyncio.Event()
    gate.block = True
    await _stop(Host([tool_round(("c1", "t", "{}"))], [FakeTool("t", WRITE)], gate=gate), gate.asked)

    async def think() -> AsyncIterator[StreamEvent]:
        yield TextDelta("Well")
        asked.set()
        await asyncio.Event().wait()

    await _stop(Host([think]), asked)
    calls, (waited, thought) = lines_of(log)
    assert ended(calls) == [("t", "cancelled", False, "nobody")]
    assert picked(waited, "outcome", "requests_without_tokens") == ("stopped", 1)
    assert picked(thought, "outcome", "requests_without_tokens", "output_tokens") == ("stopped", 1, None)


async def test_a_host_that_asks_for_no_more_events_leaves_a_line_too(log: pytest.LogCaptureFixture) -> None:
    host = Host([text_round("Hello")])
    turn_events = host.loop.run_turn((), Message.user("hi"))
    assert isinstance(turn_events, AsyncGenerator)
    async with aclosing(cast("AsyncGenerator[AgentEvent, None]", turn_events)) as events:
        await anext(events)
        await anext(events)
    _, (turn,) = lines_of(log)
    assert picked(turn, "outcome", "requests", "requests_without_tokens") == ("stopped", 1, 1)


async def test_a_turn_that_the_host_dropped_takes_nothing_from_the_next_one(
    log: pytest.LogCaptureFixture,
) -> None:
    """A script can break out of a turn and start another one: Python closes the first one meanwhile."""
    read = tool_round(("c1", "t", "{}"))
    host = Host([text_round("Hello"), read, text_round("Done.")], [FakeTool("t", READ)])
    dropped = cast("AsyncGenerator[AgentEvent, None]", host.loop.run_turn((), Message.user("hi")))
    await anext(dropped)
    await anext(dropped)
    async for _ in host.loop.run_turn((), Message.user("again")):
        await dropped.aclose()  # more than once does nothing
    (call,), (first, second) = lines_of(log)
    assert picked(first, "outcome", "requests") == ("stopped", 1)
    assert picked(second, "outcome", "requests", "tool_calls") == ("completed", 2, 1)
    assert call["turn"] == second["turn"]


async def test_a_bug_that_ends_the_turn_is_a_warning(log: pytest.LogCaptureFixture) -> None:
    class Broken(AgentLoop):
        def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
            return self._run()

        async def _run(self) -> AsyncGenerator[AgentEvent, None]:
            raise KeyError("what the user wrote")
            yield  # an async generator

    for detail in (False, True):
        loop = ActivityRecord(ActivityLog.JSON, detail=detail).watch_loop(Broken())
        with pytest.raises(KeyError):
            async for _ in loop.run_turn((), Message.user("hi")):
                pass
    _, (plain, detailed) = lines_of(log)
    assert picked(plain, "outcome", "error", "requests") == ("failed", "KeyError", 0)
    assert "what the user wrote" not in str(plain)
    assert detailed["error_text"] == "'what the user wrote'"
    assert {record.levelno for record in log.records} == {logging.WARNING}


async def test_a_denial_its_repetition_and_a_late_approval(
    log: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    again = tool_round(("c1", "t", "{}"))
    gate = Teller(ApprovalDecision.DENIED)
    await Host([again, again, text_round("No.")], [FakeTool("t", WRITE)], gate=gate).turn()

    clock = LoopClock(monkeypatch)

    class Late(ApprovalGate):
        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            clock.ahead += LIMIT_S + 1
            request.tell(DecidedBy.USER)
            return ApprovalDecision.APPROVED

    budgets = AgentBudgets(approval_timeout_s=LIMIT_S)
    tool = FakeTool("t", WRITE)
    await Host([again, text_round("Late.")], [tool], gate=Late(), budgets=budgets).turn()
    assert tool.calls == []
    calls, _ = lines_of(log)
    assert ended(calls) == [
        ("t", "denied", False, "user"),
        ("t", "repeated_denial", False, "not_asked"),
        ("t", "unanswered", False, "nobody"),
    ]


@pytest.mark.parametrize("detail", [False, True])
async def test_a_tool_that_fails_says_the_kind_and_only_with_detail_the_text(
    detail: bool, log: pytest.LogCaptureFixture
) -> None:
    fails = FakeTool("fails", EXTERNAL, error=ToolExecutionError("no\nnote\x07 there"))
    breaks = FakeTool("breaks", READ, error=ValueError("a value of the stage"))
    script = [tool_round(("c1", "fails", "{}"), ("c2", "breaks", "{}")), text_round("Sorry.")]
    await Host(script, [fails, breaks], detail=detail).turn()
    (failed, broken), (turn,) = lines_of(log)
    assert picked(failed, "outcome", "ran", "error") == ("tool_error", True, "ToolExecutionError")
    assert picked(broken, "outcome", "ran", "error") == ("unexpected", True, "ValueError")
    assert turn["outcome"] == "completed"
    texts = [line.get("error_text", "not there") for line in (failed, broken, turn)]
    assert texts == (["no note\\u0007 there", "a value of the stage", None] if detail else ["not there"] * 3)


async def test_a_call_that_the_loop_refuses_has_its_line(log: pytest.LogCaptureFixture) -> None:
    """The executor does not see it: there are too many in one answer, or the answer was cut."""
    tool = FakeTool("t", WRITE)
    many = tool_round(("c1", "t", "{}"), ("c2", "t", '{"a": 1}'))
    cut = tool_round(("c3", "t", '{"a"'))
    done = cut[-1]
    assert isinstance(done, Done)
    cut[-1] = replace(done, finish_reason=FinishReason.LENGTH)
    budgets = AgentBudgets(max_calls_per_round=1)
    await Host([many, cut, text_round("Done.")], [tool], budgets=budgets).turn()
    calls, (turn,) = lines_of(log)
    assert ended(calls) == [
        ("t", "ok", True, "user"),
        ("t", "not_executed", False, "not_asked"),
        ("t", "not_executed", False, "not_asked"),
    ]
    assert {line["effect"] for line in calls} == {"write"}
    assert (turn["tool_calls"], len(tool.calls)) == (3, 1)


async def test_a_stopped_call_does_not_hide_the_first_one_of_the_next_turn(
    log: pytest.LogCaptureFixture,
) -> None:
    tool = FakeTool("t", WRITE, sleep_s=60)
    cut = Done(Message.assistant(tool_calls=(ToolCall("c2", "t", '{"a"'),)), FinishReason.LENGTH)
    host = Host([tool_round(("c1", "t", "{}")), [cut], text_round("Done.")], [tool])
    await _stop(host, tool.started)
    await host.turn()
    calls, turns = lines_of(log)
    assert [line["outcome"] for line in calls] == ["cancelled", "not_executed"]
    assert [turn["tool_calls"] for turn in turns] == [1, 1]


@pytest.mark.parametrize("detail", [False, True])
async def test_a_name_that_the_model_made_up_is_its_own_text(
    detail: bool, log: pytest.LogCaptureFixture
) -> None:
    script = [tool_round(("c1", "delete /World/Plan\n now", "{}")), text_round("Sorry.")]
    await Host(script, [FakeTool("t", READ)], detail=detail).turn()
    (call,), _ = lines_of(log)
    assert picked(call, "outcome", "effect", "decided_by") == ("unknown_tool", None, "not_asked")
    assert call["tool"] == ("delete /World/Plan now" if detail else None)


async def test_an_answer_that_is_cut_or_missing_is_not_a_failure(log: pytest.LogCaptureFixture) -> None:
    cut = Done(Message.assistant("The cube is"), FinishReason.LENGTH)
    await Host([[cut]]).turn()
    forever = [tool_round(("c1", "t", "{}")), [Done(Message.assistant(""), FinishReason.STOP)]]
    await Host(forever, [FakeTool("t", READ)], budgets=AgentBudgets(max_tool_rounds=1)).turn()
    _, turns = lines_of(log)
    assert [picked(turn, "outcome", "cut_by", "no_answer") for turn in turns] == [
        ("completed", "output_limit", False),
        ("tool_budget_exhausted", None, True),
    ]
    assert {record.levelno for record in log.records if record.name == ACTIVITY_LOGGER} == {logging.INFO}


# What the record must not do -----------------------------------------------------------------


def _scripts() -> list[Script]:
    busy = StreamError(ProviderErrorKind.SERVER, "busy", 503, retryable=True)
    return [
        [busy],
        tool_round(("c1", "read", "{}"), ("c2", "edit", "{}"), ("c3", "nothing", "{}"), text="Let me see"),
        tool_round(("c4", "breaks", "{}")),
        text_round("That is all."),
    ]


async def test_the_turn_is_the_same_with_and_without_a_record(log: pytest.LogCaptureFixture) -> None:
    turns: list[list[AgentEvent]] = []
    for style in ActivityLog:
        tools = [FakeTool("read"), FakeTool("edit", WRITE), FakeTool("breaks", error=ValueError("x"))]
        host = Host(_scripts(), tools, style=style)
        if style is ActivityLog.OFF:
            assert isinstance(host.loop, ToolCallingAgentLoop)  # nothing is around it
        turns.append(await host.turn())
        assert (len(text_lines(log)) == 0) is (style is ActivityLog.OFF)
    assert turns[0] == turns[1] == turns[2]
    assert isinstance(turns[0][-1], TurnFinished)


async def test_a_message_that_cannot_start_a_turn_is_refused_at_once(log: pytest.LogCaptureFixture) -> None:
    with pytest.raises(ValueError, match="must be a USER message"):
        Host([]).loop.run_turn((), Message.assistant("hi"))
    assert text_lines(log) == []


async def test_a_record_that_cannot_be_written_does_not_cost_the_turn(log: pytest.LogCaptureFixture) -> None:
    class Unwritable(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            raise OSError("the disk of the log is full")

    many = tool_round(("c1", "t", "{}"), ("c2", "t", "{}"))
    host = Host([many, text_round("Done.")], [FakeTool("t")], budgets=AgentBudgets(max_calls_per_round=1))
    broken = Unwritable()
    logging.getLogger(ACTIVITY_LOGGER).addFilter(broken)
    try:
        events = await host.turn()
    finally:
        logging.getLogger(ACTIVITY_LOGGER).removeFilter(broken)
    finished = events[-1]
    assert isinstance(finished, TurnFinished)
    assert finished.new_messages[-1].content == "Done."
    assert log.messages == [
        "a tool call could not be recorded: OSError",
        "what the agent did could not be recorded: OSError",
        "what the agent did could not be recorded: OSError",
    ]


async def test_a_log_that_raises_for_every_line_does_not_cost_the_turn() -> None:
    """The warning about it goes to the same handler. Nothing else in such a turn writes to the log."""

    class Full(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise OSError("the disk of the log is full")

    many = tool_round(("c1", "t", "{}"), ("c2", "t", "{}"))
    host = Host([many, text_round("Done.")], [FakeTool("t")], budgets=AgentBudgets(max_calls_per_round=1))
    package, full = logging.getLogger("orlandodorival.lm_chat"), Full()
    package.addHandler(full)
    try:
        events = await host.turn()
    finally:
        package.removeHandler(full)
    finished = events[-1]
    assert isinstance(finished, TurnFinished)
    assert finished.new_messages[-1].content == "Done."


async def test_a_dropped_loop_does_not_wait_for_the_garbage_collector() -> None:
    """Kit warns when an extension that was turned off is still in memory."""
    record = ActivityRecord(ActivityLog.JSON)
    script = [tool_round(("c1", "t", "{}")), text_round("Done.")]
    tool = FakeTool("t", error=ToolExecutionError("x"))
    loop = record.watch_loop(
        ToolCallingAgentLoop(
            record.watch_provider(FakeProvider(*script)),
            [tool],
            FakeGate(),
            None,
            AgentSettings("m", "p"),
            on_call=record.on_call,
        )
    )
    async for _ in loop.run_turn((), Message.user("hi")):
        pass
    gone = weakref.ref(record), weakref.ref(loop)
    gc.disable()
    try:
        del record, loop
        assert [ref() for ref in gone] == [None, None]
    finally:
        gc.enable()


async def test_the_real_tools_give_no_part_of_the_stage(log: pytest.LogCaptureFixture) -> None:
    usd: Any = importlib.import_module("pxr.Usd")
    scene = UsdSceneGateway(usd.Stage.CreateInMemory())
    wrong = tool_round(("c1", "describe_prim", '{"path": "/PrivateName"}'))
    await Host([wrong, text_round("There is none.")], make_scene_tools(scene)).turn()
    (call,), _ = lines_of(log)
    assert picked(call, "outcome", "ran") == ("tool_error", True)
    assert "PrivateName" not in log.text
