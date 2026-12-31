# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.live.LiveController``: the switch, the token, the state, and the life of the server.

The server, the stage and the files are the real ones. ``RecordingLiveView`` is where Kit has its window.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import sys
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.activity import ACTIVITY_LOGGER
from orlandodorival.lm_chat.app.live import LiveController, LiveState, LiveView
from orlandodorival.lm_chat.app.live_setup import HIDDEN_TOKEN
from orlandodorival.lm_chat.app.live_token import TOKEN_FILE, TokenStore
from orlandodorival.lm_chat.app.settings import SettingsStore
from orlandodorival.lm_chat.domain.errors import SceneApplyError
from orlandodorival.lm_chat.domain.values import JsonObject
from orlandodorival.lm_chat.live_server.host import DENIED_TEXT, NOT_ASKED_TEXTS
from orlandodorival.lm_chat.live_server.questions import NotAsked

from ..cli.helpers import CREATE_LID
from .host_support import RecordingView, TwoStages, User, between_frames
from .support import (
    MAKE_CRATE,
    PATIENCE,
    TOKEN,
    ManualClock,
    Reply,
    connected,
    http,
    modern,
    until,
)

LONGEST_CLOSE = 3.0  # seconds, a requirement


class RecordingLiveView(RecordingView, LiveView):
    """What the window would show, the section included."""

    def __init__(self, *broken: str) -> None:
        super().__init__(*broken)
        self.states: list[LiveState] = []

    def show_live(self, state: LiveState) -> None:
        self._check("show_live")
        self.states.append(state)

    @property
    def state(self) -> LiveState:
        return self.states[-1]


class Kit:
    """An Omniverse with LM Chat, whose settings file is in a folder of the test."""

    def __init__(self, folder: Path) -> None:
        self.stages = TwoStages(folder)
        self.settings = folder / "settings" / "settings.json"
        self.token_file = self.settings.with_name(TOKEN_FILE)
        self.clock = ManualClock()
        self.view = RecordingLiveView()
        self.live = self.controller()
        self.live.bind_view(self.view)
        self.user = User(self.live.questions, self.view, self.clock)

    def controller(self) -> LiveController:
        return LiveController(
            self.stages, lambda: False, settings_path=self.settings, clock=self.clock, windows=False
        )

    def write(self, **live_server: object) -> None:
        self.settings.parent.mkdir(exist_ok=True)
        self.settings.write_text(json.dumps({"schema_version": 2, "live_server": live_server}), "utf-8")

    def saved(self) -> object:
        return json.loads(self.settings.read_text("utf-8"))["live_server"]

    @property
    def token(self) -> str:
        token = TokenStore(self.token_file).read()
        assert token is not None
        return token

    async def settled(self) -> None:
        """Wait until the server is as the switch says."""
        assert self.live.task is not None
        await asyncio.wait_for(asyncio.shield(self.live.task), PATIENCE)

    @property
    def port(self) -> int:
        assert self.live.url is not None
        return int(self.live.url.split(":")[2].partition("/")[0])

    def request(self, method: str = "tools/list", token: str | None = None) -> bytes:
        """A request with the token of the file, or with ``token``."""
        request = modern(self.port, method)
        return request.replace(TOKEN.encode(), (token or self.token).encode(), 1)

    async def ask(self, request: bytes) -> Reply:
        async with connected(self.port) as wire:
            wire.send(request)
            return await wire.reply()


@pytest.fixture
async def kit(tmp_path: Path) -> AsyncGenerator[Kit]:
    """The port of its server is a free one, another each time."""
    made = Kit(tmp_path)
    made.write(enabled=False, port=0)
    yield made
    await made.live.close()


# ------------------------------------------------------------------------------- the switch


async def test_it_is_off_by_default_and_leaves_no_trace(tmp_path: Path) -> None:
    kit = Kit(tmp_path)
    kit.live.start()
    assert kit.live.task is None
    assert (kit.view.state.on, kit.view.state.status) == (False, "Off. No other AI can reach the stage.")
    assert not kit.settings.parent.exists()
    await kit.live.close()
    assert not kit.settings.parent.exists()


async def test_the_switch_starts_it_and_the_next_omniverse_starts_with_it(kit: Kit) -> None:
    kit.live.switch(on=True)
    assert kit.view.state.status == "Starting..."
    await kit.settled()
    assert kit.view.state.status == f"On, at {kit.live.url}, for this computer only."
    assert (await kit.ask(kit.request())).status == 200
    assert kit.saved() == {"enabled": True, "port": 0}
    token = kit.token
    await kit.live.close()
    assert kit.saved() == {"enabled": True, "port": 0}  # closing Omniverse is not turning it off

    again = kit.controller()
    again.start()
    assert again.task is not None
    await again.task
    assert again.url is not None
    assert kit.token == token  # what the user gave to Claude Code stays right
    again.switch(on=False)
    await again.task
    assert again.url is None
    assert kit.saved() == {"enabled": False, "port": 0}
    await again.close()


async def test_clicks_that_come_while_it_starts_or_closes_are_not_lost(kit: Kit) -> None:
    before = len(asyncio.all_tasks())
    listening = 1 if sys.platform == "win32" else 0  # there asyncio waits for a connection in a task
    for clicks in ([True, False], [True, False, True], [False, True, False], [True]):
        for on in clicks:
            kit.live.switch(on=on)
            await asyncio.sleep(0)
        await kit.settled()
        may_run = before + (listening if clicks[-1] else 0)
        await until(lambda: len(asyncio.all_tasks()) <= may_run)  # noqa: B023 - done before the next one
        assert (kit.live.url is not None) == clicks[-1]
        assert kit.view.state.on == clicks[-1]


async def test_a_port_that_is_taken_is_told_and_can_be_tried_again(
    kit: Kit, caplog: pytest.LogCaptureFixture
) -> None:
    told: list[str] = []
    kit.live.on_notice = told.append
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        kit.write(enabled=True, port=other.getsockname()[1])
        kit.live.start()
        assert not kit.view.state.failed
        await kit.settled()
        assert kit.view.state.on
        assert kit.view.state.failed  # so the header does not say that it is on
        (notice,) = told
        assert notice.startswith(
            "Other AIs cannot reach the open stage: their server is not running. The MCP"
        )
        assert kit.view.state.status.startswith("Not running. The MCP server cannot use port ")
        assert "press the gear, and open the tab MCP" in kit.view.state.status
        assert "is not running" in caplog.text
    kit.live.switch(on=False)
    assert not kit.view.state.failed
    kit.live.switch(on=True)
    await kit.settled()
    assert not kit.view.state.failed
    assert (await kit.ask(kit.request())).status == 200
    assert len(told) == 1


@pytest.mark.parametrize("port", [80, 99999, -5])
async def test_a_port_that_cannot_be_used_is_told(kit: Kit, port: int) -> None:
    kit.write(enabled=True, port=port)
    kit.live.start()
    await kit.settled()
    assert "must be from 1024 to 65535" in kit.view.state.status


async def test_a_settings_file_that_cannot_be_read_leaves_it_off(kit: Kit) -> None:
    kit.settings.write_text("{", "utf-8")
    kit.live.start()
    assert kit.live.task is None
    assert not kit.view.state.on
    assert "The settings could not be read: settings.json is not valid JSON" in kit.view.state.status


async def test_a_switch_that_cannot_be_saved_works_for_this_time_and_says_so(kit: Kit) -> None:
    kit.settings.write_text("{", "utf-8")
    kit.live.switch(on=True)
    if kit.live.task is not None:
        await kit.settled()
    assert "could not be saved" in kit.view.state.status
    assert kit.settings.read_text("utf-8") == "{"


@pytest.mark.usefixtures("no_home")
async def test_a_user_without_a_home_folder_gets_an_error_and_not_a_crash(tmp_path: Path) -> None:
    live = LiveController(TwoStages(tmp_path), lambda: False)
    view = RecordingLiveView()
    live.bind_view(view)
    live.start()
    live.switch(on=True)
    assert live.task is not None
    await live.task
    assert "no home folder" in view.state.status
    assert live.url is None
    live.show_token(shown=True)
    live.new_token()
    assert "no home folder" in view.state.status
    await live.close()


# ------------------------------------------------------------------------------- the token


async def test_the_token_is_shown_only_when_the_user_asks(kit: Kit, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    kit.live.switch(on=True)
    await kit.settled()
    await kit.ask(kit.request())
    await kit.ask(kit.request(token="x" * 43))
    token = kit.token
    assert not any(token in repr(state) + str(state.setup) for state in kit.view.states)
    assert HIDDEN_TOKEN in kit.view.state.setup.claude_code

    kit.live.show_token(shown=True)
    state = kit.view.state
    assert state.token_is_shown
    assert state.setup.claude_code.endswith(f'--header "Authorization: Bearer {token}"')
    assert token in state.setup.codex_token
    assert token not in state.setup.codex + state.setup.token_note + state.status + repr(state)
    kit.live.show_token(shown=False)
    assert token not in kit.view.state.setup.claude_code + kit.view.state.setup.codex_token

    assert token not in caplog.text
    assert token not in kit.settings.read_text("utf-8")


async def test_a_new_token_disconnects_everybody(kit: Kit) -> None:
    kit.live.switch(on=True)
    await kit.settled()
    old, port = kit.token, kit.port
    kit.write(enabled=True, port=port)  # the same one after the restart, as for a user
    kit.live.switch(on=False)
    kit.live.switch(on=True)
    await kit.settled()
    kit.live.show_token(shown=True)
    async with connected(kit.port) as wire:
        wire.send(kit.request())
        assert (await wire.reply()).status == 200
        kit.live.new_token()
        assert not kit.view.state.token_is_shown
        await kit.settled()
        assert await wire.closed()
    assert kit.port == port
    assert kit.token != old
    assert (await kit.ask(kit.request(token=old))).status == 401
    assert (await kit.ask(kit.request())).status == 200


async def test_an_ai_with_an_old_token_is_told_once_in_the_chat(kit: Kit) -> None:
    """LMCHAT-167. The AI hears 401, and the user of LM Chat only saw that nothing came."""
    told: list[str] = []
    kit.live.on_notice = told.append
    kit.live.switch(on=True)
    await kit.settled()
    old = kit.token
    kit.live.new_token()
    await kit.settled()
    without = kit.request().replace(b"Authorization: ", b"X-Nothing: ")
    assert (await kit.ask(without)).status == 401
    assert told == []  # it sent none, as a program that only looks who listens
    for _ in range(2):
        assert (await kit.ask(kit.request(token=old))).status == 401
    (notice,) = told
    assert "a token that is not the one of LM Chat, such as an old one" in notice
    assert old not in notice
    assert (await kit.ask(kit.request())).status == 200


async def test_a_new_token_during_the_start_is_the_one_that_counts(kit: Kit) -> None:
    kit.live.switch(on=True)
    for turns in range(4):
        for _ in range(turns):
            await asyncio.sleep(0)
        old = TokenStore(kit.token_file).read_or_make()
        kit.live.new_token()
        await kit.settled()
        assert (await kit.ask(kit.request(token=old))).status == 401
        assert (await kit.ask(kit.request())).status == 200


async def test_a_token_that_cannot_be_written_stays_the_old_one(
    kit: Kit, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit.live.switch(on=True)
    await kit.settled()
    token = kit.token

    def refuse(*_: object, **__: object) -> None:
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr("os.replace", refuse)
        kit.live.new_token()
    assert "The token is still the old one: cannot write" in kit.view.state.status
    assert kit.token == token
    assert (await kit.ask(kit.request())).status == 200


@pytest.mark.parametrize("content", ["", "{", "[]", '{"token": 5}', '{"token": ""}'])
async def test_a_damaged_token_file_gets_a_new_token(kit: Kit, content: str) -> None:
    kit.token_file.write_text(content, "utf-8")
    kit.live.show_token(shown=True)
    assert "There is no token yet" in kit.view.state.status
    kit.live.switch(on=True)
    await kit.settled()
    assert (await kit.ask(kit.request())).status == 200


async def test_a_weak_token_in_the_file_is_refused_and_a_new_one_repairs_it(kit: Kit) -> None:
    kit.token_file.write_text('{"token": "secret"}', "utf-8")
    kit.token_file.chmod(0o600)
    kit.live.switch(on=True)
    await kit.settled()
    assert "Not running. The token of the MCP server must have 32 characters" in kit.view.state.status
    assert "secret" not in kit.view.state.status
    kit.live.new_token()
    await kit.settled()
    assert (await kit.ask(kit.request())).status == 200


# ------------------------------------------------------------------------------- the state


async def test_the_section_shows_who_is_there_and_what_was_asked(kit: Kit) -> None:
    kit.live.switch(on=True)
    await kit.settled()
    await kit.ask(kit.request())
    [client] = kit.view.state.clients
    assert client.startswith('"test client 1.2", last heard at ')
    assert kit.view.state.refusals == ""

    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    call = call.replace(TOKEN.encode(), kit.token.encode(), 1)
    asking = asyncio.create_task(kit.ask(call))
    await kit.user.answers(approve=False)
    await asking
    assert kit.view.state.calls[0].endswith("apply_scene_ops: you said no")
    assert "without asking you again" in kit.view.state.refusals
    kit.live.ask_again()
    assert kit.view.state.refusals == ""

    kit.live.switch(on=False)
    await kit.settled()
    assert kit.view.state.clients == ()
    assert kit.view.state.calls  # what happened stays to be read
    kit.live.switch(on=True)
    await kit.settled()
    assert kit.view.state.calls == ()


async def test_a_view_that_fails_changes_nothing_for_the_others(
    kit: Kit, caplog: pytest.LogCaptureFixture
) -> None:
    kit.view.broken = ("show_live",)
    kit.live.switch(on=True)
    await kit.settled()
    assert (await kit.ask(kit.request())).status == 200
    assert "could not update the section" in caplog.text


@pytest.mark.parametrize("stage_changes", ["ask", "approve-writes", "deny-all"])
async def test_no_setting_of_the_chat_answers_for_the_user(kit: Kit, stage_changes: str) -> None:
    """Each change of another AI is a question and a click, whatever the file says (LMCHAT-124)."""
    permissions = {
        "stage_changes": stage_changes,
        "approval_without_window": "approve-writes",
        "allow_python": True,
        "file_server": {"allow_writes": True},
    }
    live_server = {"enabled": True, "port": 0}
    kit.settings.write_text(
        json.dumps({"schema_version": 2, "live_server": live_server, **permissions}), "utf-8"
    )
    kit.live.start()
    await kit.settled()
    lid: JsonObject = {"ops": [CREATE_LID]}
    for count, (arguments, approve) in enumerate([(MAKE_CRATE, False), (lid, True)], start=1):
        call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": arguments})
        asking = asyncio.create_task(kit.ask(call.replace(TOKEN.encode(), kit.token.encode(), 1)))
        await kit.user.answers(approve=approve, count=count)
        assert ((await asking).text == DENIED_TEXT) is not approve
    assert kit.stages.crates() == [False, False]


async def test_without_a_window_a_port_that_is_taken_sends_the_user_to_the_file(kit: Kit) -> None:
    """There is no gear to press."""
    kit.live.bind_view(None)
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        kit.write(enabled=True, port=other.getsockname()[1])
        kit.live.start()
        await kit.settled()
    assert '"port" in "live_server"' in kit.live.state.status
    assert "gear" not in kit.live.state.status


async def test_without_a_view_others_read_and_every_change_is_refused(kit: Kit) -> None:
    kit.live.bind_view(None)
    kit.live.switch(on=True)
    await kit.settled()
    assert (await kit.ask(kit.request())).status == 200
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    reply = await kit.ask(call.replace(TOKEN.encode(), kit.token.encode(), 1))
    assert reply.text == NOT_ASKED_TEXTS[NotAsked.NOBODY]
    assert kit.stages.crates() == [False, False]


# ------------------------------------------------------------------------------- the log


async def _some_calls(kit: Kit, caplog: pytest.LogCaptureFixture) -> list[str]:
    """A read, a change that the user approves, one that they deny, and the same again. Gives the lines."""
    caplog.set_level(logging.INFO)
    kit.live.switch(on=True)
    await kit.settled()

    def call(tool: str, arguments: JsonObject) -> bytes:
        request = modern(kit.port, "tools/call", {"name": tool, "arguments": arguments})
        return request.replace(TOKEN.encode(), kit.token.encode(), 1)

    await kit.ask(call("find_prims", {"name_contains": "crate"}))
    lid: JsonObject = {"ops": [CREATE_LID]}
    for count, (arguments, approve) in enumerate([(MAKE_CRATE, True), (lid, False)], start=1):
        asking = asyncio.create_task(kit.ask(call("apply_scene_ops", arguments)))
        await kit.user.answers(approve=approve, count=count)
        await asking
    await kit.ask(call("apply_scene_ops", lid))
    return [record.getMessage() for record in caplog.records if record.name == ACTIVITY_LOGGER]


async def test_the_log_has_a_line_for_each_call_of_another_ai(
    kit: Kit, caplog: pytest.LogCaptureFixture
) -> None:
    lines = await _some_calls(kit, caplog)
    write = "LM-Chat tool: turn=- tool=apply_scene_ops effect=write"
    starts = [
        "LM-Chat tool: turn=- tool=find_prims effect=read outcome=ok ran=true decided_by=not_needed",
        f"{write} outcome=ok ran=true decided_by=user",
        f"{write} outcome=denied ran=false decided_by=user",
        f"{write} outcome=repeated_denial ran=false decided_by=not_asked",
    ]
    assert all(line.startswith(start) for line, start in zip(lines, starts, strict=True))
    assert all(line.endswith(" asked_by=other_ai") for line in lines)
    for private in ("Crate", "crate", "Lid", "test client", kit.token):
        assert private not in "".join(lines)


async def test_the_line_says_when_nobody_was_asked_or_answered(
    kit: Kit, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LM_CHAT_ACTIVITY_LOG", "json")
    caplog.set_level(logging.INFO)
    kit.live.switch(on=True)
    await kit.settled()
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    call = call.replace(TOKEN.encode(), kit.token.encode(), 1)
    asking = asyncio.create_task(kit.ask(call))
    await kit.user.sees()
    kit.clock.advance(50)
    await asking
    await until(lambda: kit.view.question is None)
    kit.live.bind_view(None)
    await kit.ask(call)
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == ACTIVITY_LOGGER]
    assert [(line["outcome"], line["decided_by"], line["asked_by"]) for line in lines] == [
        ("cancelled", "nobody", "other_ai"),
        ("auto_denied", "not_asked", "other_ai"),
    ]


async def test_the_log_of_the_calls_can_be_turned_off(kit: Kit, caplog: pytest.LogCaptureFixture) -> None:
    kit.settings.write_text('{"live_server": {"port": 0}, "activity_log": "off"}', "utf-8")
    assert await _some_calls(kit, caplog) == []


# ------------------------------------------------------------------------------- clicks in Omniverse


@pytest.fixture
async def frames(kit: Kit) -> Kit:
    """``kit`` with the clock that LM Chat has in Omniverse. The others have one that the test moves.

    That clock once asked the running loop for the time, so Approve, Deny and the token did nothing there.
    ``kit/tests/test_live_server.py`` clicks on the real buttons, in Omniverse.
    """
    kit.live = LiveController(kit.stages, lambda: False, settings_path=kit.settings, windows=False)
    with between_frames():
        kit.live.bind_view(kit.view)
        kit.live.switch(on=True)
    await kit.settled()
    return kit


async def _answered(kit: Kit, *, approve: bool) -> Reply:
    """What another AI is told when the user clicks until it counts: it does not in the first half second."""
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    asking = asyncio.create_task(kit.ask(call.replace(TOKEN.encode(), kit.token.encode(), 1)))
    await until(lambda: kit.view.question is not None)
    async with asyncio.timeout(PATIENCE):
        while (question := kit.view.question) is not None:
            with between_frames():
                kit.live.questions.answer(question.number, approve=approve)
            await asyncio.sleep(0.05)
    return await asking


async def test_approve_works_when_no_loop_is_running(frames: Kit) -> None:
    assert "isError" not in (await _answered(frames, approve=True)).result
    assert frames.stages.crates() == [True, False]


async def test_deny_and_the_section_work_when_no_loop_is_running(frames: Kit) -> None:
    """While the server is on, the section asks the clock too: it says whether other AIs are paused."""
    live, view = frames.live, frames.view
    assert (await _answered(frames, approve=False)).text == DENIED_TEXT
    assert frames.stages.crates() == [False, False]
    assert "without asking you again" in view.state.refusals
    with between_frames():
        live.ask_again()
        assert view.state.refusals == ""
        live.show_token(shown=True)
        assert frames.token in view.state.setup.claude_code
        live.show_token(shown=False)
        assert HIDDEN_TOKEN in view.state.setup.claude_code
        old = frames.token
        live.new_token()
    await frames.settled()
    assert frames.token != old
    assert live.url is not None
    assert live.url in view.state.status
    with between_frames():
        live.switch(on=False)
    await frames.settled()
    assert live.url is None


# ------------------------------------------------------------------------------- the end


async def test_a_change_of_another_ai_that_stops_halfway_is_told_in_the_chat(
    kit: Kit, monkeypatch: pytest.MonkeyPatch
) -> None:
    def halfway(_ops: object) -> None:
        raise SceneApplyError(0, "no", rolled_back=False)

    told: list[str] = []
    kit.live.on_notice = told.append
    kit.live.switch(on=True)
    await kit.settled()
    monkeypatch.setattr(kit.stages, "apply", halfway)
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    asking = asyncio.create_task(kit.ask(call.replace(TOKEN.encode(), kit.token.encode(), 1)))
    await kit.user.answers(approve=True, count=1)
    assert "the rollback FAILED" in (await asking).text
    (notice,) = told
    assert notice.startswith("Another AI: a change failed halfway, and LM Chat could not take it back")


async def test_closing_with_a_client_connected_and_a_question_open(kit: Kit) -> None:
    before = len(asyncio.all_tasks())
    kit.live.switch(on=True)
    await kit.settled()
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    async with connected(kit.port) as idle, connected(kit.port) as wire:
        idle.send(kit.request())
        await idle.reply()
        wire.send(call.replace(TOKEN.encode(), kit.token.encode(), 1))
        question = await kit.user.sees()
        await kit.user.reads()
        shown = len(kit.view.states)
        start = time.monotonic()
        closing = kit.live.close()
        assert kit.view.question is None  # at once: in Omniverse the loop may never run again
        assert not kit.live.questions.answer(question.number, approve=True)
        await closing
        assert time.monotonic() - start < LONGEST_CLOSE
        assert "stopped serving" in (await wire.reply()).text
        assert await idle.closed()
    assert len(kit.view.states) == shown  # the window can be gone
    kit.live.switch(on=True)  # nothing starts it again
    kit.live.new_token()
    assert await kit.live.close() is None
    assert kit.live.url is None
    assert kit.stages.crates() == [False, False]
    await until(lambda: len(asyncio.all_tasks()) == before)


async def test_turning_it_off_takes_the_question_away_at_once(kit: Kit) -> None:
    """The button for it is next to Approve: a click on that one right after it must do nothing."""
    kit.live.switch(on=True)
    await kit.settled()
    call = modern(kit.port, "tools/call", {"name": "apply_scene_ops", "arguments": MAKE_CRATE})
    asking = asyncio.create_task(kit.ask(call.replace(TOKEN.encode(), kit.token.encode(), 1)))
    question = await kit.user.sees()
    await kit.user.reads()
    kit.live.switch(on=False)
    assert kit.view.question is None
    assert not kit.live.questions.answer(question.number, approve=True)
    assert "stopped serving" in (await asking).text
    assert kit.stages.crates() == [False, False]


async def test_closing_during_the_start_leaves_nothing_open(kit: Kit) -> None:
    for turns in range(5):
        live = kit.controller()
        live.switch(on=True)
        for _ in range(turns):
            await asyncio.sleep(0)
        await live.close()
        assert live.url is None
        SettingsStore(kit.settings).switch_live_server(on=False)


async def test_a_request_without_the_token_learns_nothing(kit: Kit) -> None:
    kit.live.switch(on=True)
    await kit.settled()
    for headers in ({"Authorization": None}, {"Origin": "http://127.0.0.1"}, {"Host": "evil.example"}):
        reply = await kit.ask(http(kit.port, b"{}", headers))
        assert reply.status in {401, 403, 421}
    assert kit.view.state.clients == ()
