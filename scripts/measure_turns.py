# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Measure whether a long chat grows or slows down: the time of each turn, and the memory.

    python scripts/measure_turns.py
    python scripts/measure_turns.py --turns 1000

One process runs a chat of many turns, without Omniverse, a network or a GPU. Only the model is
simulated: the logic of the chat window (``app.chat``), the agent loop, the scene tools, the USD stage
(``usd-core``) and the saved chat are the real ones, and the chat goes to a temporary folder. Nothing is
drawn: ``kit._transcript`` limits what the window itself keeps. It needs
``pip install -r requirements-test.txt``.

In each turn the model reads the scene, with two tools whose results have a few thousand characters, and
answers. Every fifth turn it also moves an object with ``apply_scene_ops``. After each turn the chat is
saved. The next turn starts when that has ended. At the end, the saved chat must be the whole chat.

The table has one line for every few turns:

- turn ms: the median time of the last turns up to that one, and its two parts;
- agent ms: the loop, the tools, and building what the model is sent. The model itself takes no time;
- save ms: from there until the chat is on the disk. A thread writes it, and the user can send meanwhile;
- memory: what the process has resident;
- chat KB: the size of the file of the chat.

The two lines after it compare the last turn with an early one. The figures depend on the machine:
compare only runs on the same one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "exts" / "orlandodorival.lm_chat"))

from orlandodorival.lm_chat.agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest  # noqa: E402
from orlandodorival.lm_chat.app.chat import ChatController  # noqa: E402
from orlandodorival.lm_chat.app.compose import build_services  # noqa: E402
from orlandodorival.lm_chat.app.history import HistoryStore  # noqa: E402
from orlandodorival.lm_chat.app.sessions import SessionManager  # noqa: E402
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile  # noqa: E402
from orlandodorival.lm_chat.domain import (  # noqa: E402
    Done,
    FinishReason,
    Message,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
)
from orlandodorival.lm_chat.providers import (  # noqa: E402
    ChatProvider,
    ChatRequest,
    ModelInfo,
    ProviderConfig,
    ProviderKind,
)
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage  # noqa: E402

RACKS, BOXES = 8, 8  # the stage: racks, with so many boxes each
EARLY = 50  # the turn that the last one is compared with: by then everything is loaded
WINDOW = 10  # a time of the table is the median of so many turns
CHANGE_EVERY = 5
TITLES = ("turn", "turn ms", "agent ms", "save ms", "memory MB", "chat KB")


class SimulatedModel(ChatProvider):
    """Reads the stage, sometimes changes it, and answers: always the same for the same turn."""

    def __init__(self) -> None:
        self._steps: list[ToolCall | str] = []

    def start(self, turn: int) -> None:
        """Plan the rounds of ``turn``."""
        calls: list[tuple[str, dict[str, object]]] = [("scene_snapshot", {}), ("find_prims", {"type_name": "Cube"})]
        if turn % CHANGE_EVERY == 0:
            box = f"/World/Rack_{turn % RACKS}/Box_{turn % BOXES}"
            op = {"action": "set_transform", "path": box, "translate": [turn / 10, 0, 0.5]}
            calls.append(("apply_scene_ops", {"ops": [op]}))
        self._steps = [
            *(ToolCall(f"call_{turn}_{n}", name, json.dumps(args)) for n, (name, args) in enumerate(calls)),
            f"Turn {turn}: the stage has what you asked for. " + "Each object is listed with its path. " * 8,
        ]

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """The next round of the turn. ``request`` is built, as for a real model, and not read."""
        step = self._steps.pop(0)
        if isinstance(step, str):
            for start in range(0, len(step), 20):
                yield TextDelta(step[start : start + 20])
            yield Done(Message.assistant(step), FinishReason.STOP)
            return
        yield ToolCallDelta(0, step.id, step.name, step.arguments_json)
        yield Done(Message.assistant(tool_calls=(step,)), FinishReason.TOOL_CALLS)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """One model."""
        return (ModelInfo("simulated"),)

    async def aclose(self) -> None:
        """Nothing to release."""


class ApproveAll(ApprovalGate):
    """The user of this script says yes to every change."""

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Yes."""
        return ApprovalDecision.APPROVED


class TimedChat(ChatController):
    """The logic of the chat window. ``ready_at`` is when a turn ended and the user could send again."""

    ready_at = 0.0

    def set_status(self, text: str) -> None:
        """Note the time: the last status of a turn is the one that says it."""
        super().set_status(text)
        self.ready_at = time.perf_counter()


def write_stage(path: Path) -> None:
    """Write a stage of racks with boxes."""
    lines = ["#usda 1.0", "(", '    defaultPrim = "World"', ")", 'def Xform "World"', "{"]
    for rack in range(RACKS):
        lines += [f'    def Xform "Rack_{rack}"', "    {"]
        for box in range(BOXES):
            lines += [
                f'        def Cube "Box_{box}"',
                "        {",
                f"            double3 xformOp:translate = ({box}, {rack}, 0)",
                '            uniform token[] xformOpOrder = ["xformOp:translate"]',
                "        }",
            ]
        lines.append("    }")
    path.write_text("\n".join([*lines, "}", ""]), encoding="utf-8")


def memory_mb() -> float:
    """The resident memory of this process; NaN where this script cannot tell."""
    pid = os.getpid()
    if sys.platform == "win32":
        command = ["powershell", "-NoProfile", "-Command", f"[long]((Get-Process -Id {pid}).WorkingSet64/1024)"]
    else:
        command = ["ps", "-o", "rss=", "-p", str(pid)]
    try:
        return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout) / 1024
    except (OSError, ValueError, subprocess.CalledProcessError):
        return float("nan")


class Figures:
    """The times of every turn, and the memory of some."""

    def __init__(self) -> None:
        self.agent: list[float] = []
        self.save: list[float] = []
        self.memory: dict[int, float] = {}

    def median_ms(self, turn: int, *parts: list[float]) -> float:
        """The median time of the turns up to ``turn``, with these ``parts`` added up."""
        totals = [sum(times) for times in zip(*parts, strict=True)]
        return statistics.median(totals[max(0, turn - WINDOW) : turn]) * 1000

    def turn_ms(self, turn: int) -> float:
        """The median time of whole turns up to ``turn``."""
        return self.median_ms(turn, self.agent, self.save)


async def run(folder: Path, turns: int, every: int) -> Figures:
    """Run the chat, and print a line of the table for every ``every`` turns."""
    write_stage(folder / "racks.usda")
    stage = UsdFileStage.open(folder / "racks.usda")
    model = SimulatedModel()
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
    services = await build_services(
        AppSettings((ProviderProfile("Simulated", config, default_model="simulated"),), "Simulated"),
        approval=ApproveAll(),
        scene=stage.gateway,
        provider_factory=lambda _config: model,
    )
    chats = SessionManager(HistoryStore(folder / "chats"))
    chat = TimedChat(chats)
    chat.attach(services.loop, services.description)
    figures = Figures()
    for turn in range(1, turns + 1):
        model.start(turn)
        started = time.perf_counter()
        task = chat.submit(f"Question {turn}: what is in the racks, and where is each box?")
        if task is None:
            raise SystemExit(f"turn {turn} did not start: {chat.status}")
        await task
        figures.save.append(time.perf_counter() - chat.ready_at)
        figures.agent.append(chat.ready_at - started)
        if not chat.history or not chat.history[-1].content.startswith(f"Turn {turn}:"):
            raise SystemExit(f"turn {turn} has no answer: {chat.status}")
        if chats.saved_count != len(chat.history):
            raise SystemExit(f"turn {turn} was not saved")
        if turn % every == 0 or turn in (1, EARLY, turns):
            figures.memory[turn] = memory_mb()
            files = [path for path in (folder / "chats").iterdir() if path.stem == chats.current.id]
            row = (
                str(turn),
                f"{figures.turn_ms(turn):.1f}",
                f"{figures.median_ms(turn, figures.agent):.1f}",
                f"{figures.median_ms(turn, figures.save):.1f}",
                f"{figures.memory[turn]:.0f}",
                f"{sum(path.stat().st_size for path in files) / 1024:.0f}",
            )
            print("  ".join(f"{cell:>9}" for cell in row), flush=True)
    failed = [m.tool_result.content for m in chat.history if m.tool_result and m.tool_result.is_error]
    if failed:
        raise SystemExit(f"{len(failed)} tool calls failed, the first with: {failed[0]}")
    if HistoryStore(folder / "chats").load(chats.current.id).messages != chat.history:
        raise SystemExit("the saved chat is not the chat")
    return figures


def main() -> None:
    """Run the chat and print the table."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--turns", type=int, default=500, help="how many turns the chat has")
    parser.add_argument("--every", type=int, default=50, help="how many turns there are between two lines")
    options = parser.parse_args()
    if options.turns <= EARLY or options.every < 1:
        parser.error(f"--turns must be more than {EARLY}, and --every at least 1")
    print("  ".join(f"{title:>9}" for title in TITLES))
    with tempfile.TemporaryDirectory(prefix="lm-chat-turns-") as folder:
        figures = asyncio.run(run(Path(folder), options.turns, options.every))
    last = options.turns
    memory = figures.memory[last] / figures.memory[EARLY]
    print(f"\nmemory at turn {last}: {memory:.2f} times that of turn {EARLY} (goal: 1.20 or less)")
    slower = figures.turn_ms(last) / figures.turn_ms(EARLY)
    print(f"time of turn {last}: {slower:.2f} times that of turn {EARLY} (goal: 2.00 or less)")


if __name__ == "__main__":
    main()
