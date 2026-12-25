# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the tests of LM Chat as the host: a window, a user, and an Omniverse with two stages."""

from __future__ import annotations

import asyncio
from asyncio import events
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from orlandodorival.lm_chat.domain.scene import (
    ApplyResult,
    AssetAuditLimits,
    LayerStackReport,
    MissingAssetsReport,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
    ValuesBefore,
)
from orlandodorival.lm_chat.live_server.questions import (
    GUARD_TICKS,
    TICK_SECONDS,
    Question,
    Questions,
    QuestionView,
)
from orlandodorival.lm_chat.scene.gateway import SceneGateway
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage

from ..cli.helpers import CRATE, copy_example
from .support import ManualClock, until


class RecordingView(QuestionView):
    """What the window would show. ``broken`` names the methods that raise, as omni.ui can."""

    def __init__(self, *broken: str) -> None:
        self.broken = broken
        self.question: Question | None = None
        self.notice = ""
        self.progress: tuple[int, int] | None = None
        self.asked: list[Question] = []

    def _check(self, name: str) -> None:
        if name in self.broken:
            raise TypeError(f"{name} refused")

    def show_question(self, question: Question) -> None:
        self._check("show_question")
        self.question, self.notice = question, ""
        self.asked.append(question)

    def show_progress(self, seconds_left: int, waiting: int) -> None:
        self._check("show_progress")
        self.progress = (seconds_left, waiting)

    def show_notice(self, text: str) -> None:
        self._check("show_notice")
        self.question, self.notice, self.progress = None, text, None

    def hide_question(self) -> None:
        self._check("hide_question")
        self.question, self.notice, self.progress = None, "", None


class User:
    """Somebody in front of the window, who reads a question for a moment before the click."""

    def __init__(self, questions: Questions, view: RecordingView, clock: ManualClock) -> None:
        self.questions = questions
        self.view = view
        self.clock = clock

    async def sees(self, count: int = 1) -> Question:
        """Wait until ``count`` questions were asked in all, and return the one that is shown."""
        await until(lambda: len(self.view.asked) >= count and self.view.question is not None)
        assert self.view.question is not None
        return self.view.question

    async def reads(self, ticks: int = GUARD_TICKS) -> None:
        for _ in range(ticks):
            await turns()
            self.clock.advance(TICK_SECONDS)
        await turns()

    async def answers(self, *, approve: bool, count: int = 1) -> None:
        """Read question ``count`` and click."""
        question = await self.sees(count)
        await self.reads()
        with between_frames():
            assert self.questions.answer(question.number, approve=approve)


@contextmanager
def between_frames() -> Generator[None]:
    """Where a click comes from in Omniverse, which runs its loop for one step in each frame.

    omni.ui calls the code of its widgets on the thread of the loop, but between two of those steps. No loop
    is running then, so what needs one raises, here as there. omni.ui only logs it: the button does nothing.
    """
    loop = asyncio.get_running_loop()
    events._set_running_loop(None)  # asyncio has it for programs that run a loop themselves
    try:
        yield
    finally:
        events._set_running_loop(loop)


async def turns(count: int = 5) -> None:
    """Give the loop some turns, which is what a frame of Omniverse does."""
    for _ in range(count):
        await asyncio.sleep(0)


class TwoStages(SceneGateway):
    """The scene port of an Omniverse in which the user can open the other stage at any time."""

    def __init__(self, folder: Path) -> None:
        self.files = [UsdFileStage.open(copy_example(folder, name)) for name in ("first.usda", "second.usda")]
        self.open = 0
        self.opened = 1  # how many times a stage was opened: the key, as in Kit, is never used again

    def open_other(self) -> None:
        self.open = 1 - self.open
        self.opened += 1

    @property
    def _now(self) -> SceneGateway:
        return self.files[self.open].gateway

    def crates(self) -> list[bool]:
        """For each stage, whether the change of ``MAKE_CRATE`` was made in it."""
        return [bool(file.usd_stage.GetPrimAtPath(CRATE)) for file in self.files]  # pyright: ignore

    def stage_key(self) -> object:
        return self.opened

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        return self._now.snapshot(limits)

    def describe_prim(self, path: str) -> PrimDetail:
        return self._now.describe_prim(path)

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        return self._now.find_prims(query)

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        return self._now.audit_missing_assets(limits)

    def layer_stack(self) -> LayerStackReport:
        return self._now.layer_stack()

    def values_before(self, ops: Sequence[SceneOp]) -> tuple[ValuesBefore, ...]:
        return self._now.values_before(ops)

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        return self._now.apply(ops)
