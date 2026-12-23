# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The memory that the undo steps of a CLI session may take, and what the user is told about it."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from orlandodorival.lm_chat.cli import session as session_module
from orlandodorival.lm_chat.cli.console import Console
from orlandodorival.lm_chat.cli.output import TextOutput
from orlandodorival.lm_chat.cli.session import LayerAwareStage, StageSession, open_session, open_stage
from orlandodorival.lm_chat.cli.terminal import LineReader
from orlandodorival.lm_chat.domain import JsonObject

from ..agent.fakes import FakeGate, FakeProvider, text_round, tool_round
from .helpers import CRATE, apply_call, copy_example, factory_for, has_prim, scripted_settings, usd_stage

TURNS = 6


def _resize(size: int) -> JsonObject:
    return {"action": "set_attribute", "path": CRATE, "name": "size", "value": float(size)}


async def _resized(tmp_path: Path) -> StageSession:
    """A session whose first turn makes a crate; each other one gives it another size, in two batches."""
    create: JsonObject = {"action": "create_prim", "path": CRATE, "prim_type": "Cube"}
    rounds = [tool_round(apply_call("c0", create)), text_round("ok")]
    for turn in range(1, TURNS):
        calls = (apply_call(f"a{turn}", _resize(100 + turn)), apply_call(f"b{turn}", _resize(turn)))
        rounds += [tool_round(*calls), text_round("ok")]
    return await open_session(
        open_stage(copy_example(tmp_path)),
        scripted_settings(),
        approval=FakeGate(),
        provider_factory=factory_for(FakeProvider(*rounds)),
        environ={},
    )


def _size(session: StageSession) -> float:
    return usd_stage(session.stage).GetAttributeAtPath(f"{CRATE}.size").Get()


async def test_every_turn_can_be_undone_within_the_limit(tmp_path: Path) -> None:
    async with await _resized(tmp_path) as session:
        for _ in range(TURNS):
            await session.ask("go on")
        for turn in range(TURNS - 1, 1, -1):
            assert _size(session) == turn
            assert session.undo()
        assert session.undo()
        assert session.undo()
        assert not has_prim(session.stage, CRATE)
        assert not session.undo()
        assert session.dropped_undo_steps == 0
        assert not session.changed


async def test_over_the_limit_the_oldest_turns_stay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_module, "MAX_UNDO_BYTES", 0)
    err = io.StringIO()
    async with await _resized(tmp_path) as session:
        console = Console(session, LineReader(io.StringIO()), TextOutput(io.StringIO(), err), err)
        for _ in range(TURNS):
            await console.turn("go on")
        assert session.dropped_undo_steps == TURNS - 1

        assert console.undo()  # the newest one is always kept
        assert _size(session) == TURNS - 2
        history = session.history
        assert not console.undo()
        assert _size(session) == TURNS - 2
        assert session.history == history  # the model still knows of the turns that stay
    assert f"Nothing to undo. {TURNS - 1} earlier turn(s) took too much memory to keep." in err.getvalue()


async def test_an_export_does_not_hold_the_steps_after_it(tmp_path: Path) -> None:
    """The console remembers what it wrote, to say at the end whether something is not saved."""
    err = io.StringIO()
    async with await _resized(tmp_path) as session:
        console = Console(session, LineReader(io.StringIO()), TextOutput(io.StringIO(), err), err)
        assert console.save(tmp_path / "copy.usda")
        await console.turn("go on")
        assert isinstance(session.stage, LayerAwareStage)
        assert session.stage.undo_bytes > 0
        assert console.undo()
        assert session.stage.undo_bytes == 0
        assert console.finish() == 0
    assert "not saved" not in err.getvalue()  # the copy has what the stage has
