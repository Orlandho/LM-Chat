# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Measure what long chats send to the model: does it fit, is it valid, and what does it cost.

    python scripts/measure_context.py
    python scripts/measure_context.py --only cost --ceilings 40000 60000 100000 --kept 0.5 0.67

It needs no network, key or Omniverse, and takes about a minute. The agent loop, the scene tools, the
provider adapters and the USD stage are the real ones. The model is simulated: it asks for the tools that
a plan says, counts tokens with a simple rule, and refuses a request that is longer than its window. For
Claude it also checks that nothing before a thinking block changed, and works out what the prompt cache
reads and writes, by the rules of https://platform.claude.com/docs/en/build-with-claude/prompt-caching .

- ``window``: a model with a window of 32,000 tokens and nine turns that read a lot, and one with 16,000 and
  twenty turns that read a little. How many are answered, and how many requests are refused on the way?
- ``random``: random turns, with calls that fail or are denied, stops, refusals, closing requests, undone
  turns and reopened chats. No request may have a call without its result, or a result without its call, in
  the body of any adapter.
- ``follow``: a question that reads a lot and five more about the same scene. How many tokens go in?
- ``cost``: calculated, not measured: what 30 long turns cost with the largest Claude model, with the
  prices of ``evals/prices.json``.

To measure another version of LM Chat, put its extension folder in ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import random
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("orlandodorival") is None:
    sys.path.insert(0, str(ROOT / "exts" / "orlandodorival.lm_chat"))

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    HistoryShortened,
    ToolCallingAgentLoop,
    TurnFinished,
)
from orlandodorival.lm_chat.cli.session import headless_system_prompt, open_stage
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    JsonObject,
    Message,
    ProviderErrorKind,
    ReasoningBlock,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolEffect,
    ToolExecutionError,
    ToolSpec,
    Usage,
)
from orlandodorival.lm_chat.providers import (
    ChatProvider,
    ChatRequest,
    ModelInfo,
    anthropic,
    gemini,
    openai_compat,
)
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

LOOKBACK = 20  # blocks before a breakpoint where the cache looks for what was written
TOKEN = re.compile(r"[A-Za-z]{1,5}|\d{1,3}|[^\sA-Za-z\d]|\s{2,}")
"""About 2.3 characters each on what LM Chat sends, as the current Claude models have."""


@lru_cache(maxsize=20_000)
def tokens(text: str) -> int:
    """How many tokens the simulated model counts in ``text``."""
    return len(TOKEN.findall(text))


# The model ----------------------------------------------------------------------------------


Block = tuple[str, str, int]
"""One block of a request: its kind, what tells it from others, and its tokens."""


def blocks(body: JsonObject) -> list[Block]:
    """The blocks of an Anthropic request in the order of the cache: tools, system, messages."""
    tools = json.dumps(
        [{k: v for k, v in tool.items() if k != "cache_control"} for tool in body.get("tools", [])]
    )
    found: list[Block] = [("tools", tools, tokens(tools))]
    for block in body.get("system", []):
        found.append(("system", block["text"], tokens(block["text"])))
    for message in body["messages"]:
        content = message["content"]
        for block in [{"type": "text", "text": content}] if isinstance(content, str) else content:
            kind = block["type"]
            if kind == "thinking":
                found.append((kind, block["signature"], int(block["signature"].split(":")[1])))
                continue
            text = {
                "text": lambda b: b["text"],
                "tool_use": lambda b: json.dumps([b["id"], b["name"], b["input"]]),
                "tool_result": lambda b: b["content"] + b["tool_use_id"],
            }[kind](block)
            found.append((kind, f"{message['role']} {text}", tokens(text) + 4))
    return found


class PromptCache:
    """The prompt cache of Claude, for requests that come within five minutes of each other."""

    def __init__(self) -> None:
        self._written: set[int] = set()

    def use(self, body: JsonObject, found: Sequence[Block], marks: Sequence[int]) -> tuple[int, int]:
        """The tokens of ``body`` that are read from the cache and those written to it."""
        ends = [i for i in range(len(found)) if "cache_control" in _last_marked(body, found, i)]
        if "cache_control" in body:
            ends.append(len(found) - 1)
        choice = json.dumps(body.get("tool_choice"))
        keys = [hash((mark, choice if i > 1 else "")) for i, mark in enumerate(marks)]
        read = 0
        for end in ends:
            position, seen = end, 0
            while position >= 0 and seen < LOOKBACK:
                if keys[position] in self._written:
                    read = max(read, position + 1)
                    break
                kind = found[position][0]
                position -= 1
                while kind in ("tool_use", "tool_result") and position >= 0 and found[position][0] == kind:
                    position -= 1
                seen += 1
        self._written.update(keys[end] for end in ends)
        sizes = [size for _, _, size in found]
        last = max(ends, default=-1) + 1
        return sum(sizes[:read]), sum(sizes[read:last])


def _last_marked(body: JsonObject, found: Sequence[Block], index: int) -> JsonObject:
    """The part of ``body`` that carries the breakpoint of the block ``index``, if it can have one."""
    if found[index][0] == "tools":
        return body["tools"][-1] if body.get("tools") else {}
    return body["system"][-1] if found[index][0] == "system" else {}


@dataclass
class Sent:
    """What one request cost."""

    total: int
    read: int
    written: int
    output: int


Answer = Callable[[ChatRequest], Message | StreamError]
"""What the model says to a request."""


class SimulatedModel(ChatProvider):
    """A Claude model that answers as ``answer`` says and has a hard window. See the module docstring."""

    def __init__(self, answer: Answer, window: int, *, thinking: int = 0, tells: bool = True) -> None:
        self.answer = answer
        self.window = window
        self.sent: list[Sent] = []
        self.refused = 0
        self.asked = 0  # for its window
        self.problems: list[str] = []
        self._thinking = thinking
        self._tells = tells
        self._cache = PromptCache()

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        self.problems += wire_problems(request)
        body = anthropic.build_body(request)
        found = blocks(body)
        marks = [0]
        for kind, text, _ in found:
            if kind == "thinking" and text.split(":")[2] != str(marks[-1]):
                self.problems.append("something before a thinking block changed")
            marks.append(hash((marks[-1], kind, text)))
        total = sum(size for _, _, size in found)
        if total > self.window:
            self.refused += 1
            yield StreamError(ProviderErrorKind.CONTEXT_LENGTH, "prompt is too long", 400)
            return
        message = self.answer(request)
        if isinstance(message, StreamError):
            yield message
            return
        if self._thinking:
            signature = f"sig:{self._thinking}:{marks[-1]}"
            message = replace(message, reasoning=(ReasoningBlock("", signature),))
        output = tokens(message.content) + sum(tokens(c.arguments_json) for c in message.tool_calls)
        output += self._thinking
        read, written = self._cache.use(body, found, marks[1:])
        self.sent.append(Sent(total, read, written, output))
        usage = Usage(total, output, read, written)
        if total + output > self.window:
            yield Done(Message.assistant(message.content[:20] or "."), FinishReason.CONTEXT_WINDOW, usage)
            return
        if message.content:
            yield TextDelta(message.content)
        yield Done(message, FinishReason.TOOL_CALLS if message.tool_calls else FinishReason.STOP, usage)

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``."""
        self.asked += 1
        return self.window if self._tells else None

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        return (ModelInfo("simulated"),)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""


def wire_problems(request: ChatRequest) -> list[str]:
    """What is wrong with the calls and results of ``request`` in the body of each adapter."""
    problems = []
    calls: list[str] = []
    results: list[str] = []
    for message in openai_compat.build_body(request)["messages"]:
        if message["role"] == "tool":
            results.append(message["tool_call_id"])
            continue
        if calls != results:
            problems.append("openai_compat: calls and results do not match")
        calls, results = [call["id"] for call in message.get("tool_calls", [])], []
    if calls != results:
        problems.append("openai_compat: the last calls and results do not match")
    for name, turns, use, result in (
        ("anthropic", _anthropic_turns(request), "tool_use", "tool_result"),
        ("gemini", _gemini_turns(request), "functionCall", "functionResponse"),
    ):
        waiting: list[str] = []
        for role, parts in turns:
            given = [key for kind, key in parts if kind == result]
            if given != waiting or (given and role != "user"):
                problems.append(f"{name}: calls and results do not match")
            waiting = [key for kind, key in parts if kind == use]
        if waiting:
            problems.append(f"{name}: the last calls have no result")
        if turns[0][0] != "user":
            problems.append(f"{name}: the first message is not from the user")
    return problems


def _anthropic_turns(request: ChatRequest) -> list[tuple[str, list[tuple[str, str]]]]:
    turns = []
    for message in anthropic.build_body(request)["messages"]:
        content = message["content"]
        parts = (
            []
            if isinstance(content, str)
            else [(b["type"], b.get("id", b.get("tool_use_id", ""))) for b in content]
        )
        turns.append((message["role"], parts))
    return turns


def _gemini_turns(request: ChatRequest) -> list[tuple[str, list[tuple[str, str]]]]:
    return [
        (
            content["role"],
            [
                (kind, part[kind].get("id", ""))
                for part in content["parts"]
                for kind in part
                if kind.startswith("function")
            ],
        )
        for content in gemini.build_body(request)["contents"]
    ]


# The chat -----------------------------------------------------------------------------------


class Gate(ApprovalGate):
    """Approves, or denies as often as ``denies`` says."""

    def __init__(self, rng: random.Random, denies: float = 0.0) -> None:
        self._rng = rng
        self._denies = denies

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        return ApprovalDecision.DENIED if self._rng.random() < self._denies else ApprovalDecision.APPROVED


class Fetch(Tool):
    """An external tool, as an MCP server would give one: long output, and sometimes it fails."""

    _SPEC = ToolSpec(
        "fetch_page",
        "Fetch a page.",
        '{"type": "object", "properties": {"size": {"type": "integer"}}}',
        ToolEffect.EXTERNAL,
    )

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._SPEC

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        return "Fetch a page"

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``."""
        size = int(str(arguments.get("size", 100)))
        if size % 7 == 0:
            raise ToolExecutionError("the page is broken " * size)
        return "a line of the page; café 茶 " * size


def write_stage(folder: Path, prims: int = 900) -> Path:
    """A stage with many cubes that have a position, in groups of 30."""
    path = folder / "cell.usda"
    with path.open("w", encoding="utf-8") as file:
        file.write('#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World"\n{\n')
        for group in range(prims // 30):
            file.write(f'    def Xform "Station_{group}"\n    {{\n')
            for cube in range(29):
                file.write(
                    f'        def Cube "Part_{group}_{cube}"\n        {{\n'
                    f"            double size = {cube + 1}\n"
                    f"            double3 xformOp:translate = ({cube * 1.5}, {group * 2.25}, 0)\n"
                    '            uniform token[] xformOpOrder = ["xformOp:translate"]\n        }\n\n'
                )
            file.write("    }\n\n")
        file.write("}\n")
    return path


@dataclass
class Chat:
    """What a host does: it keeps the messages of each turn and sends them with the next one."""

    model: SimulatedModel
    stage: Any
    gate: ApprovalGate
    extra: tuple[Tool, ...] = ()
    budgets: AgentBudgets = field(default_factory=AgentBudgets)
    history: list[Message] = field(default_factory=list)
    notices: list[HistoryShortened] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.reopen()

    def reopen(self) -> None:
        """A new agent loop, as after a restart."""
        scene = self.stage.gateway
        settings = AgentSettings("simulated", headless_system_prompt(python=False), self.budgets)
        tools = (*make_scene_tools(scene), *self.extra)

        async def no_wait(_seconds: float) -> None:
            return None

        self._loop = ToolCallingAgentLoop(self.model, tools, self.gate, scene, settings, sleep=no_wait)

    async def ask(self, text: str, stop_after: int | None = None) -> TurnFinished | None:
        """One turn; stopped by the user after ``stop_after`` events. None when nothing is left of it."""
        finished: TurnFinished | None = None

        async def run() -> None:
            nonlocal finished
            count = 0
            async for event in self._loop.run_turn(tuple(self.history), Message.user(text)):
                if isinstance(event, HistoryShortened):
                    self.notices.append(event)
                if isinstance(event, TurnFinished):
                    finished = event
                count += 1
                if count == stop_after and finished is None:
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel()

        try:
            await asyncio.create_task(run())
        except asyncio.CancelledError:
            if stop_after is None:
                raise
        if finished is not None:
            self.history.extend(finished.new_messages)
        return finished


def plan(*rounds: Sequence[tuple[str, JsonObject]], answer: str = "") -> Answer:
    """A model that asks for each of ``rounds`` in every turn and then gives ``answer``."""

    def say(request: ChatRequest) -> Message:
        done = 0
        for message in reversed(request.messages):
            if message.tool_calls:
                done += 1
            elif message.role.value == "user":
                break
        if done >= len(rounds) or not request.tools:
            return Message.assistant(answer or "The cell has 900 parts in 30 stations. " * 12)
        calls = tuple(
            ToolCall(f"toolu_{len(request.messages)}_{i}", name, json.dumps(arguments))
            for i, (name, arguments) in enumerate(rounds[done])
        )
        return Message.assistant("Let me look at the stage.", calls)

    return say


def move(turn: int) -> tuple[str, JsonObject]:
    """A call that moves ten parts."""
    ops = [
        {
            "action": "set_transform",
            "path": f"/World/Station_{turn % 30}/Part_{turn % 30}_{i}",
            "translate": [i, turn, 0],
        }
        for i in range(10)
    ]
    return "apply_scene_ops", {"ops": ops}


def details(turn: int, count: int = 6) -> list[tuple[str, JsonObject]]:
    """Calls that describe some parts."""
    return [
        ("describe_prim", {"path": f"/World/Station_{turn % 30}/Part_{turn % 30}_{i}"}) for i in range(count)
    ]


# The measurements -----------------------------------------------------------------------------


async def measure_window(path: Path) -> None:
    """Nine turns that read a lot, and twenty that read a little with the window of a small local model."""

    def much(turn: int) -> Answer:
        root = f"/World/Station_{turn}"
        return plan(
            [("scene_snapshot", {"max_prims": 300})],
            [("find_prims", {"type_name": "Cube", "limit": 300}), ("scene_snapshot", {"root": root})],
            details(turn),
        )

    def little(turn: int) -> Answer:
        return plan([("find_prims", {"name_contains": f"Part_{turn}_"})], details(turn, 4))

    for window, turns, reads in ((32_000, 9, much), (16_000, 20, little)):
        for tells in (True, False):
            model = SimulatedModel(plan(), window, thinking=200, tells=tells)
            chat = Chat(model, open_stage(path), Gate(random.Random(1)))
            answered = 0
            for turn in range(turns):
                model.answer = reads(turn)
                finished = await chat.ask(
                    f"What is in station {turn}, and how does it compare with the others?"
                )
                assert finished is not None
                answered += finished.error is None and finished.cut_by is None
            print(
                f"window {window:,} ({'the server tells it' if tells else 'nobody tells it'}): {answered} of "
                f"{turns} answered, {model.refused} requests refused, largest "
                f"{max(s.total for s in model.sent):,} tokens, {len(chat.notices)} notices, "
                f"asked {model.asked} times"
            )
            _show_problems(model)


async def measure_follow(path: Path) -> None:
    """A question that reads a lot, and five more about the same."""
    price = _largest_claude()
    for window in (12_000, 16_000, 32_000, 1_000_000):
        model = SimulatedModel(plan(), window)
        chat = Chat(model, open_stage(path), Gate(random.Random(1)))
        failed = 0
        for turn in range(6):
            first = [("scene_snapshot", {"max_prims": 150})], details(0)
            model.answer = plan(*(first if turn == 0 else [details(turn, 1)]))
            finished = await chat.ask("Describe the cell." if turn == 0 else f"And how large is part {turn}?")
            failed += finished is None or finished.error is not None
        cost = sum(price.cost(s.total, s.output, s.read, s.written) for s in model.sent)
        print(
            f"follow-ups, window {window:>9,}: {sum(s.total for s in model.sent):>7,} input tokens in "
            f"{len(model.sent)} requests ({cost:.3f} USD), {model.refused} refused, {failed} turns failed"
        )
        _show_problems(model)


def _largest_claude() -> Any:
    """The price of the largest Claude model."""
    sys.path.insert(0, str(ROOT))
    from evals.pricing import find_price

    return find_price("anthropic", "claude-opus-5-6", date(2026, 12, 24))


async def measure_cost(path: Path, ceilings: Sequence[int], kept: Sequence[float], turns: int = 30) -> None:
    """What long turns cost with the largest Claude model."""
    price = _largest_claude()
    budget = None
    if importlib.util.find_spec("orlandodorival.lm_chat.agent._budget") is not None:
        from orlandodorival.lm_chat.agent import _budget as budget
    before = (budget.CEILING, budget.KEPT) if budget else (0, 0.0)
    rows = [(c, k) for c in ceilings or [before[0]] for k in kept or [before[1]]] if budget else [before]
    cases = (
        (1, "each changes the stage"),
        (2, "every other one changes the stage"),
        (0, "none changes the stage"),
    )
    for every, name in cases:
        for ceiling, part in rows:
            if budget:
                budget.CEILING, budget.KEPT = ceiling, part
            model = SimulatedModel(plan(), 1_000_000, thinking=300)
            chat = Chat(model, open_stage(path), Gate(random.Random(1)))
            for turn in range(turns):
                rounds = [
                    [
                        ("scene_snapshot", {"max_prims": 200}),
                        ("find_prims", {"name_contains": f"Part_{turn}"}),
                    ],
                    details(turn),
                ]
                if every and turn % every == 0:
                    rounds.append([move(turn)])
                model.answer = plan(*rounds)
                finished = await chat.ask(f"Check station {turn} and put its first parts in a row.")
                assert finished is not None and finished.error is None
            cost = sum(price.cost(s.total, s.output, s.read, s.written) for s in model.sent)
            plain = sum(price.cost(s.total, s.output) for s in model.sent)
            sent = [s.total for s in model.sent]
            print(
                f"{turns} turns, {name}: {cost:.2f} USD ({plain:.2f} without a cache), "
                f"{sum(sent):,} tokens in, largest {max(sent):,}, {len(chat.notices)} notices"
                + (f", ceiling {ceiling:,}, kept {part:.2f}" if budget else "")
            )
            _show_problems(model)
    if budget:
        budget.CEILING, budget.KEPT = before


@dataclass
class RandomResult:
    """What came out of the random turns."""

    ends: Counter[str] = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)
    refused: int = 0
    requests: int = 0
    notices: int = 0


async def random_turns(stage: Any, turns: int, seed: int) -> RandomResult:
    """``turns`` random turns in chats of random lengths, with random windows."""
    rng = random.Random(seed)
    result = RandomResult()
    while turns > 0:
        length = min(turns, rng.choice((3, 10, 40)))
        await _random_chat(stage, length, rng, result)
        turns -= length
    return result


async def _random_chat(stage: Any, turns: int, rng: random.Random, result: RandomResult) -> None:
    window = rng.choice((16_000, 24_000, 32_000, 64_000, 200_000))
    expected: list[ProviderErrorKind] = []

    def say(request: ChatRequest) -> Message | StreamError:
        chance = rng.random()
        if chance < 0.02:
            expected.append(ProviderErrorKind.REFUSAL)
            return StreamError(ProviderErrorKind.REFUSAL, "the model declined this request")
        if chance < 0.04:
            expected.append(ProviderErrorKind.SERVER)
            return StreamError(ProviderErrorKind.SERVER, "overloaded", 529, retryable=True)
        if chance < 0.4:
            return Message.assistant(
                rng.choice(("Done.", "It has 900 parts. " * 20, "Ya está: café 茶 " * 60))
            )
        if not request.tools:
            return Message.assistant(rng.choice(("", "This is what I know.")))
        ident = f"toolu_{len(result.ends)}_{rng.randrange(10**9)}"
        calls = tuple(_random_call(f"{ident}_{i}", rng) for i in range(rng.randint(1, 3)))
        return Message.assistant(rng.choice(("", "Let me see.")), calls)

    model = SimulatedModel(say, window, thinking=rng.choice((0, 400)), tells=rng.random() < 0.7)
    budgets = AgentBudgets(max_tool_rounds=rng.choice((2, 4, 8)))
    chat = Chat(model, stage, Gate(rng, denies=0.2), (Fetch(),), budgets)
    for turn in range(turns):
        if rng.random() < 0.1:  # the chat is opened again from its file: equal messages, other objects
            chat.history = [_copy(message) for message in chat.history]
            chat.reopen()
        if chat.history and rng.random() < 0.05:  # an undone turn
            start = max(i for i, m in enumerate(chat.history) if m.role.value == "user")
            del chat.history[start:]
        expected.clear()
        stop = rng.randrange(1, 12) if rng.random() < 0.1 else None
        text = f"question {turn} " + "and one more thing, " * rng.choice((0, 0, 5, 200))
        finished = await chat.ask(text, stop)
        if finished is None:
            result.ends["stopped, nothing left"] += 1
        elif finished.error is None:
            result.ends[finished.reason.value] += 1
        elif finished.error.kind in expected:
            result.ends[f"{finished.error.kind.value} (asked for)"] += 1
        else:
            result.ends["FAILED"] += 1
            result.problems.append(f"window {window}: {finished.error.kind.value}: {finished.error.message}")
    result.problems += model.problems
    result.refused += model.refused
    result.requests += len(model.sent)
    result.notices += len(chat.notices)


def _random_call(ident: str, rng: random.Random) -> ToolCall:
    group, part = rng.randrange(30), rng.randrange(35)  # some parts do not exist
    path = f"/World/Station_{group}/Part_{group}_{part}"
    name, arguments = rng.choice(
        (
            ("describe_prim", {"path": path}),
            ("describe_prim", {"path": path}),
            ("find_prims", {"limit": rng.choice((20, 200, 500))}),
            ("scene_snapshot", {"max_prims": rng.choice((50, 300, 900))}),
            (
                "apply_scene_ops",
                {"ops": [{"action": "set_transform", "path": path, "translate": [group, part, 0]}]},
            ),
            ("fetch_page", {"size": rng.choice((1, 50, 700, 1500))}),
            ("no_such_tool", {}),
            ("describe_prim", {"wrong": 1}),
        )
    )
    text = json.dumps(arguments)
    return ToolCall(ident, name, text if rng.random() > 0.03 else text[:-2])


def _copy(message: Message) -> Message:
    result = message.tool_result
    return replace(message, tool_result=None if result is None else replace(result))


async def measure_random(path: Path, turns: int, seed: int) -> None:
    """Many random turns."""
    result = await random_turns(open_stage(path), turns, seed)
    ends = ", ".join(f"{name} {count}" for name, count in sorted(result.ends.items()))
    print(
        f"random: {sum(result.ends.values()):,} turns (seed {seed}), {result.requests:,} requests, "
        f"{result.refused} refused as too long, {result.notices} notices; {ends}; "
        f"{len(result.problems)} problems"
    )
    for problem, count in Counter(result.problems).most_common(5):
        print(f"  {count} x {problem}")


def _show_problems(model: SimulatedModel) -> None:
    for problem, count in Counter(model.problems).most_common(5):
        print(f"  PROBLEM, {count} x {problem}")


async def main(argv: Iterable[str] | None = None) -> None:
    """Run the measurements."""
    names = ("window", "random", "follow", "cost")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", choices=names, nargs="*", default=names)
    parser.add_argument("--turns", type=int, default=1200, help="random turns")
    parser.add_argument("--seed", type=int, default=90)
    parser.add_argument("--ceilings", type=int, nargs="*", default=[], help="limits to compare, in tokens")
    parser.add_argument("--kept", type=float, nargs="*", default=[], help="parts to keep to compare")
    options = parser.parse_args(None if argv is None else list(argv))
    with tempfile.TemporaryDirectory() as folder:
        path = write_stage(Path(folder))
        for name in options.only:
            start = time.perf_counter()
            if name == "window":
                await measure_window(path)
            elif name == "random":
                await measure_random(path, options.turns, options.seed)
            elif name == "follow":
                await measure_follow(path)
            else:
                await measure_cost(path, options.ceilings, options.kept)
            print(f"  ({name}: {time.perf_counter() - start:.0f} s)\n")


if __name__ == "__main__":
    asyncio.run(main())
