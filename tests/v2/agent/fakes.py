# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scripted fakes for agent loop tests: provider, approval gate and tools."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import cast

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalGate, ApprovalRequest, ToolExecutor
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    JsonObject,
    Message,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolEffect,
    ToolSpec,
)
from orlandodorival.lm_chat.providers import ChatProvider, ChatRequest, ModelInfo
from orlandodorival.lm_chat.tools.base import Tool

Script = Sequence[StreamEvent] | Callable[[], AsyncIterator[StreamEvent]]


def text_round(text: str) -> list[StreamEvent]:
    """A round that streams ``text`` in two deltas and ends with Done."""
    half = len(text) // 2
    return [TextDelta(text[:half]), TextDelta(text[half:]), Done(Message.assistant(text), FinishReason.STOP)]


def tool_round(*calls: tuple[str, str, str], text: str = "") -> list[StreamEvent]:
    """A round that requests ``(id, name, arguments_json)`` calls."""
    tool_calls = tuple(ToolCall(cid, name, args) for cid, name, args in calls)
    events: list[StreamEvent] = [TextDelta(text)] if text else []
    events.extend(ToolCallDelta(i, c.id, c.name, c.arguments_json) for i, c in enumerate(tool_calls))
    events.append(Done(Message.assistant(text, tool_calls=tool_calls), FinishReason.TOOL_CALLS))
    return events


def error_round(message: str = "server down") -> list[StreamEvent]:
    return [TextDelta("partial"), StreamError(ProviderErrorKind.SERVER, message, status=500, retryable=True)]


class FakeProvider(ChatProvider):
    """Plays one script per ``stream`` call and records each request."""

    def __init__(self, *scripts: Script) -> None:
        self._scripts = list(scripts)
        self.requests: list[ChatRequest] = []
        self.closed_streams = 0

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if not self._scripts:
            raise AssertionError("FakeProvider ran out of scripts")
        script = self._scripts.pop(0)
        return self._play(script)

    async def _play(self, script: Script) -> AsyncIterator[StreamEvent]:
        try:
            if callable(script):
                async for event in script():
                    yield event
            else:
                for event in script:
                    yield event
        finally:
            self.closed_streams += 1

    async def list_models(self) -> tuple[ModelInfo, ...]:
        return (ModelInfo("fake"),)

    async def aclose(self) -> None:
        return None


class FakeGate(ApprovalGate):
    """Answers with ``decision``; records requests. ``block`` waits forever."""

    def __init__(self, decision: ApprovalDecision = ApprovalDecision.APPROVED) -> None:
        self.decision = decision
        self.requests: list[ApprovalRequest] = []
        self.block = False
        self.raise_error = False
        self.asked = asyncio.Event()

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        self.asked.set()
        if self.block:
            await asyncio.Event().wait()
        if self.raise_error:
            raise RuntimeError("dialog crashed")
        return self.decision


class LoopClock:
    """The clock of the running event loop. ``ahead`` moves it forward, so no test waits for a time limit."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ahead = 0.0
        loop = asyncio.get_running_loop()
        real = loop.time
        monkeypatch.setattr(loop, "time", lambda: real() + self.ahead)


class FakeTool(Tool):
    """A tool whose ``run`` result is set by the test."""

    def __init__(
        self,
        name: str,
        effect: ToolEffect = ToolEffect.READ,
        output: str = "ok",
        error: BaseException | None = None,
        sleep_s: float = 0.0,
        *,
        on_stage: bool = False,
    ) -> None:
        self._spec = ToolSpec(name, f"fake {name}", json.dumps({"type": "object"}), effect, on_stage=on_stage)
        self.output = output
        self.error = error
        self.sleep_s = sleep_s
        self.calls: list[JsonObject] = []
        self.previews: list[JsonObject] = []
        self.started = asyncio.Event()

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        self.previews.append(arguments)
        return f"preview of {self._spec.name} {json.dumps(arguments, sort_keys=True)}"

    async def run(self, arguments: JsonObject) -> str:
        self.calls.append(arguments)
        self.started.set()
        if self.sleep_s:
            await asyncio.sleep(self.sleep_s)
        if self.error is not None:
            raise self.error
        return self.output


def held_by(host: object) -> list[object]:
    """``host`` and all that its attributes lead to in LM Chat's own objects, except inside an executor."""
    found: list[object] = []
    pending = [host]
    while pending:
        value = pending.pop()
        if isinstance(value, ToolExecutor) or any(value is known for known in found):
            continue
        found.append(value)
        if isinstance(value, Mapping):
            pending.extend(cast("Mapping[object, object]", value).values())
        elif isinstance(value, list | tuple | set | frozenset):
            pending.extend(cast("Sequence[object]", value))
        elif type(value).__module__.startswith(("orlandodorival.", "tests.")):
            pending.extend(getattr(value, "__dict__", {}).values())
            names = [name for cls in type(value).__mro__ for name in getattr(cls, "__slots__", ())]
            pending.extend(getattr(value, name) for name in names if hasattr(value, name))
    return found
