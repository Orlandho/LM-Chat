# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit.live``, from a click to the open stage: the real panel, controller, clock and server.

Only omni.ui is a stand-in (``omni_ui``). It calls the code of a button as Omniverse does, when no asyncio
loop is running: Approve, Deny and the token did nothing in Omniverse, because the clock asked the loop.
``kit/tests/test_live_server.py`` does the same in Omniverse, with the real windows.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from types import ModuleType

import pytest

from orlandodorival.lm_chat.app.live import LiveController
from orlandodorival.lm_chat.app.live_setup import HIDDEN_TOKEN
from orlandodorival.lm_chat.app.live_token import TOKEN_FILE, TokenStore
from orlandodorival.lm_chat.live_server.host import DENIED_TEXT, REPEATED_TEXT, STAGE_CHANGED_TEXT

from .host_support import TwoStages
from .omni_ui import Screen, between_frames
from .support import MAKE_CRATE, PATIENCE, TOKEN, Reply, connected, modern, until

QUESTION = "LM Chat: another AI asks"
PANEL = "orlandodorival.lm_chat.kit.live"


class Omniverse:
    """LM Chat with its window, its own clock and the settings in a folder of the test."""

    def __init__(self, folder: Path, screen: Screen) -> None:
        self.screen = screen
        self.stages = TwoStages(folder)
        settings = folder / "settings.json"
        settings.write_text('{"live_server": {"enabled": false, "port": 0}}', "utf-8")
        self._token = TokenStore(settings.with_name(TOKEN_FILE))
        with between_frames():
            self.live = LiveController(self.stages, lambda: False, settings_path=settings, windows=False)
            self.panel = importlib.import_module(PANEL).LivePanel(self.live)
            self.panel.build()
            self.live.bind_view(self.panel)
            self.live.start()

    @property
    def token(self) -> str:
        token = self._token.read()
        assert token is not None
        return token

    async def settled(self) -> None:
        assert self.live.task is not None
        await asyncio.wait_for(asyncio.shield(self.live.task), PATIENCE)

    async def turn_on(self) -> None:
        self.screen.tick("lm_chat_live_switch", on=True)
        await self.settled()

    def other_ai_asks(self) -> asyncio.Task[Reply]:
        """Another AI sends its change, and waits for the answer."""
        assert self.live.url is not None
        port = int(self.live.url.split(":")[2].partition("/")[0])
        call = modern(port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})

        async def ask() -> Reply:
            async with connected(port) as wire:
                wire.send(call.replace(TOKEN.encode(), self.token.encode(), 1))
                return await wire.reply()

        return asyncio.create_task(ask())

    async def clicks(self, button: str) -> None:
        """Click a button of the question until it counts: it does not in the first half second."""
        await until(lambda: self.panel.question is not None)
        async with asyncio.timeout(PATIENCE):
            while self.panel.question is not None:
                self.screen.click(f"lm_chat_live_question_{button}")
                await asyncio.sleep(0.05)


@pytest.fixture
async def kit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[Omniverse]:
    screen = Screen()
    omni = ModuleType("omni")
    omni.__dict__["ui"] = screen.module()
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.ui", omni.__dict__["ui"])
    monkeypatch.delitem(sys.modules, PANEL, raising=False)
    made = Omniverse(tmp_path, screen)
    yield made
    with between_frames():
        closing = made.live.close()
        made.panel.destroy()
    await closing
    sys.modules.pop(PANEL, None)  # it has the omni.ui of this test


async def test_approve_makes_the_change(kit: Omniverse) -> None:
    await kit.turn_on()
    assert kit.live.url is not None
    assert kit.live.url in kit.screen.text("lm_chat_live_status")
    asking = kit.other_ai_asks()
    await until(lambda: kit.screen.shows(QUESTION))
    assert "/World/Crate" in kit.screen.text("lm_chat_live_question_summary")
    assert "seconds left" in kit.screen.text("lm_chat_live_question_progress")
    assert kit.stages.crates() == [False, False]
    await kit.clicks("approve")
    assert "isError" not in (await asking).result
    assert kit.stages.crates() == [True, False]
    assert not kit.screen.shows(QUESTION)


async def test_approve_after_opening_another_stage_changes_none(kit: Omniverse) -> None:
    await kit.turn_on()
    asking = kit.other_ai_asks()
    await until(lambda: kit.screen.shows(QUESTION))
    kit.stages.open_other()
    await kit.clicks("approve")
    assert (await asking).text == STAGE_CHANGED_TEXT
    assert kit.stages.crates() == [False, False]


async def test_deny_is_remembered_until_the_user_wants_to_be_asked(kit: Omniverse) -> None:
    """The last question is answered with the button that turns the server off."""
    await kit.turn_on()
    asking = kit.other_ai_asks()
    await kit.clicks("deny")
    assert (await asking).text == DENIED_TEXT
    assert (await kit.other_ai_asks()).text == REPEATED_TEXT
    assert not kit.screen.shows(QUESTION)

    kit.screen.click("lm_chat_live_ask_again")
    asking = kit.other_ai_asks()
    await kit.clicks("stop")
    assert "isError" in (await asking).result
    await kit.settled()
    assert kit.live.url is None
    assert kit.stages.crates() == [False, False]


async def test_closing_the_question_says_no(kit: Omniverse) -> None:
    await kit.turn_on()
    asking = kit.other_ai_asks()
    await until(lambda: kit.screen.shows(QUESTION))
    kit.screen.close(QUESTION)
    assert (await asking).text == DENIED_TEXT
    assert kit.stages.crates() == [False, False]


async def test_the_token_is_shown_hidden_and_changed(kit: Omniverse) -> None:
    """While the server runs: then the section also asks the clock whether other AIs are paused."""
    await kit.turn_on()
    token = kit.token
    line = "lm_chat_live_claude_code"
    assert HIDDEN_TOKEN in kit.screen.text(line)
    kit.screen.click("lm_chat_live_show_token")
    assert token in kit.screen.text(line)
    kit.screen.click("lm_chat_live_hide_token")
    assert HIDDEN_TOKEN in kit.screen.text(line)
    kit.screen.click("lm_chat_live_confirm_new_token")
    await kit.settled()
    assert kit.token != token
    assert kit.live.url is not None
    assert kit.live.url in kit.screen.text("lm_chat_live_status")
