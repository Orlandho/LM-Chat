# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""LM Chat as the host: the real server, over a real socket, on real usd-core stages, next to the real chat.

What a call did is read from the stages and not from the answer. The clock moves only when a test says so.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import (
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    SessionApproval,
    ToolCallingAgentLoop,
)
from orlandodorival.lm_chat.app.chat import ChatController
from orlandodorival.lm_chat.domain import JsonObject, StreamEvent, ToolEffect
from orlandodorival.lm_chat.live_server import host as host_module
from orlandodorival.lm_chat.live_server.calls import ServedCall
from orlandodorival.lm_chat.live_server.host import (
    CANNOT_ASK_TEXT,
    DENIED_TEXT,
    MAX_CALLS_SHOWN,
    MAX_CLIENTS_SHOWN,
    NOT_ASKED_TEXTS,
    REPEATED_TEXT,
    STAGE_CHANGED_TEXT,
    SceneHost,
)
from orlandodorival.lm_chat.live_server.port import CallDone, CallRefused, LiveClient
from orlandodorival.lm_chat.live_server.questions import MAX_IN_A_ROW, NotAsked
from orlandodorival.lm_chat.live_server.server import LiveServer
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..agent.fakes import FakeProvider, Script, text_round, tool_round
from ..cli.helpers import CRATE, CREATE_CRATE, CREATE_LID
from .host_support import RecordingView, TwoStages, User, turns
from .support import (
    ALL_TOOLS,
    MAKE_CRATE,
    META,
    MODERN_META,
    PATIENCE,
    ManualClock,
    Reply,
    asking,
    exchange,
    modern,
    modern_call,
    open_session,
    serving,
    session_call,
    until,
)

MAKE_LID: JsonObject = {"ops": [CREATE_LID]}
EDIT = tool_round(("c1", "apply_scene_ops", json.dumps(MAKE_LID)))


class Omniverse:
    """Two stages, the window, the user, and the chat if a test starts one."""

    def __init__(self, folder: Path) -> None:
        self.stages = TwoStages(folder)
        self.clock = ManualClock()
        self.chat = ChatController()
        self.host = SceneHost(self.stages, lambda: self.chat.busy, clock=self.clock)
        self.view = RecordingView()
        self.host.questions.view = self.view
        self.user = User(self.host.questions, self.view, self.clock)

    def last_call(self) -> str:
        """How the last call ended, as the user reads it."""
        return self.host.calls[0].partition(": ")[2]


@pytest.fixture
def kit(tmp_path: Path) -> Omniverse:
    return Omniverse(tmp_path)


@pytest.fixture
async def server(kit: Omniverse) -> AsyncGenerator[LiveServer]:
    async with serving(kit.host, clock=kit.clock) as running:
        yield running


@asynccontextmanager
async def changing(
    server: LiveServer, arguments: JsonObject = MAKE_CRATE
) -> AsyncGenerator[asyncio.Task[Reply]]:
    async with asking(server, modern_call(server, "apply_scene_ops", arguments)) as reply:
        yield reply


async def change(server: LiveServer, arguments: JsonObject = MAKE_CRATE) -> str:
    """The answer to a change that nobody is expected to be asked about."""
    return (await exchange(server, modern_call(server, "apply_scene_ops", arguments))).text


# ------------------------------------------------------------------------------- what is served


async def test_the_tools_are_those_of_the_agent_without_run_python(kit: Omniverse) -> None:
    offered = kit.host.tools()
    assert [spec.name for spec in offered] == ALL_TOOLS
    assert list(offered) == [tool.spec for tool in make_scene_tools(kit.stages)]


async def test_a_read_asks_nobody_and_has_text_and_data(kit: Omniverse, server: LiveServer) -> None:
    kit.host.questions.view = None  # not even with nobody to ask
    reply = await exchange(server, modern_call(server, "find_prims", {"name_contains": "conveyor"}))
    paths = reply.result["structuredContent"]["data"]["paths"]
    assert paths
    assert paths[0] in reply.text
    assert reply.text.startswith('<untrusted-data tool="find_prims"')
    assert kit.view.asked == []
    assert kit.last_call() == "done"


async def test_an_approved_change_is_made_and_its_result_has_data(kit: Omniverse, server: LiveServer) -> None:
    async with changing(server) as reply:
        question = await kit.user.sees()
        assert question.tool_name == "apply_scene_ops"
        assert question.changes == (f"Create {CRATE} (Cube)",)  # as in the card of the chat
        assert json.loads(question.arguments) == MAKE_CRATE
        assert '"test client 1.2"' in question.who
        assert kit.last_call() == "waits for you"
        assert kit.stages.crates() == [False, False]
        await kit.user.answers(approve=True)
        result = (await reply).result
    assert "isError" not in result
    assert result["structuredContent"]["data"] == {"applied": 1, "created_paths": [CRATE]}
    assert kit.stages.crates() == [True, False]
    assert kit.last_call() == "you approved it: done"
    assert (kit.view.question, kit.view.notice) == (None, "")


async def test_the_question_says_what_the_value_was_before(kit: Omniverse, server: LiveServer) -> None:
    move: JsonObject = {"action": "set_transform", "path": "/World/RoboticArm", "translate": [0, 0, 1]}
    async with changing(server, {"ops": [move]}):
        question = await kit.user.sees()
        assert question.changes == ("Set /World/RoboticArm: translate (0, 0, 0) -> (0, 0, 1)",)


async def test_no_value_can_pass_for_another_change_of_the_batch(kit: Omniverse, server: LiveServer) -> None:
    """It could fill its line up with spaces and go on with "2. ", so each change has a row and a number."""
    value = f"Crate{' ' * 200}2. Create /World/Nothing (Xform)"
    name: JsonObject = {"action": "set_attribute", "path": "/World", "name": "ui:name", "value": value}
    deletion: JsonObject = {"action": "delete_prims", "paths": ["/World/RoboticArm"]}
    async with changing(server, {"ops": [name, deletion]}):
        question = await kit.user.sees()
        assert question.summary == (
            "2 scene op(s) with deletions (op 2), applied all or nothing as one undo step:"
        )
        assert question.changes == (
            f"Set /World: ui:name to '{value}' (there is no such attribute now)",
            "Delete, with everything inside: /World/RoboticArm",
        )


async def test_the_question_warns_of_a_change_that_can_run_code(kit: Omniverse, server: LiveServer) -> None:
    script: JsonObject = {"action": "set_attribute", "path": "/World", "name": "inputs:script", "value": "x"}
    async with changing(server, {"ops": [CREATE_CRATE, script]}):
        question = await kit.user.sees()
        assert question.warning.startswith("Look closely: it sets an attribute that may hold code")
        assert question.warning.endswith("(op 2).")


# ------------------------------------------------------------------------------- nothing without a click


async def test_preparing_a_change_changes_nothing_even_after_the_approval(kit: Omniverse) -> None:
    """Only the server runs it, right after the call started. The host gives back what to run."""
    [tool] = [spec for spec in kit.host.tools() if spec.effect is ToolEffect.WRITE]
    call = ServedCall(
        "live-1",
        LiveClient("", ""),
        tool,
        MAKE_CRATE,
        deadline=kit.clock.time() + 50,
        clock=kit.clock,
        has_hung_up=lambda: False,
    )
    preparing = asyncio.create_task(kit.host.prepare(call))
    await kit.user.answers(approve=True)
    prepared = await preparing
    assert not isinstance(prepared, CallRefused)
    assert kit.stages.crates() == [False, False]
    assert kit.last_call() == "you approved it, but the other AI did not wait any more: not done"
    assert isinstance(await prepared.run(), CallDone)
    assert kit.stages.crates() == [True, False]
    with pytest.raises(RuntimeError, match="a call runs once"):
        await prepared.run()


async def test_a_denied_change_is_not_made_and_the_same_one_is_not_asked_again(
    kit: Omniverse, server: LiveServer
) -> None:
    async with changing(server) as reply:
        await kit.user.answers(approve=False)
        assert (await reply).text == DENIED_TEXT
    assert kit.last_call() == "you said no"
    again: JsonObject = {"ops": [dict(reversed(CREATE_CRATE.items()))]}  # the same, in another order
    assert await change(server, again) == REPEATED_TEXT
    assert "said no to the same change" in kit.last_call()
    # Whoever sends it: a client can use any name, and another version of the protocol.
    params: JsonObject = {"name": "apply_scene_ops", "arguments": MAKE_CRATE}
    renamed = {**MODERN_META, f"{META}clientInfo": {"name": "somebody else", "version": "9"}}
    body = modern(server, "tools/call", params).replace(
        json.dumps(MODERN_META).encode(), json.dumps(renamed).encode()
    )
    head, _, content = body.partition(b"\r\n\r\n")
    lines = [
        f"Content-Length: {len(content)}".encode() if line.startswith(b"Content-Length") else line
        for line in head.split(b"\r\n")
    ]
    assert (await exchange(server, b"\r\n".join(lines) + b"\r\n\r\n" + content)).text == REPEATED_TEXT
    session = await open_session(server)
    reply2 = await exchange(server, session_call(server, session, "apply_scene_ops", MAKE_CRATE))
    assert reply2.text == REPEATED_TEXT
    assert len(kit.view.asked) == 1
    assert kit.stages.crates() == [False, False]


async def test_the_user_can_have_the_same_change_asked_again(kit: Omniverse, server: LiveServer) -> None:
    assert not kit.host.refuses_without_asking
    async with changing(server) as reply:
        await kit.user.answers(approve=False)
        await reply
    assert kit.host.refuses_without_asking
    kit.host.ask_again()
    assert not kit.host.refuses_without_asking
    async with changing(server) as reply:
        await kit.user.answers(approve=True, count=2)
        await reply
    assert kit.stages.crates() == [True, False]


async def test_the_same_change_sent_several_times_at_once_is_asked_once(
    kit: Omniverse, server: LiveServer
) -> None:
    async with changing(server) as first, changing(server) as second, changing(server) as third:
        await kit.user.answers(approve=False)
        texts = [(await reply).text for reply in (first, second, third)]
    assert sorted(texts) == sorted([DENIED_TEXT, REPEATED_TEXT, REPEATED_TEXT])
    assert len(kit.view.asked) == 1


async def test_an_ai_that_does_not_take_a_no_stops_reaching_the_user(
    kit: Omniverse, server: LiveServer
) -> None:
    def variant(number: int) -> JsonObject:
        return {"ops": [{**CREATE_CRATE, "path": f"/World/Try{number}"}]}

    for number in range(1, MAX_IN_A_ROW + 1):
        async with changing(server, variant(number)) as reply:
            await kit.user.answers(approve=False, count=number)
            await reply
    for number in range(20, 30):
        assert await change(server, variant(number)) == NOT_ASKED_TEXTS[NotAsked.PAUSED]
    assert len(kit.view.asked) == MAX_IN_A_ROW
    assert (await exchange(server, modern_call(server, "find_prims", {}))).status == 200  # reads go on


async def test_without_a_window_a_change_is_refused_at_once(kit: Omniverse, server: LiveServer) -> None:
    kit.host.questions.view = None
    assert await change(server) == NOT_ASKED_TEXTS[NotAsked.NOBODY]
    assert kit.stages.crates() == [False, False]
    assert kit.last_call() == "refused: nobody to ask"


async def test_a_window_that_fails_approves_nothing(kit: Omniverse, server: LiveServer) -> None:
    kit.view.broken = ("show_question",)
    assert await change(server) == CANNOT_ASK_TEXT
    assert kit.stages.crates() == [False, False]
    kit.view.broken = ()
    async with changing(server) as reply:  # it was not a denial, so it is asked again
        await kit.user.answers(approve=True)
        await reply
    assert kit.stages.crates() == [True, False]


async def test_a_faulty_change_reaches_no_question(kit: Omniverse, server: LiveServer) -> None:
    faulty: JsonObject = {"ops": [{"action": "explode"}]}
    assert (await change(server, faulty)).startswith("Invalid arguments: ops[0]: 'action' must be one of")
    assert kit.last_call() == "refused: it was not a valid request"
    assert kit.view.asked == []


async def test_nobody_answers_in_time(kit: Omniverse, server: LiveServer) -> None:
    async with changing(server) as reply:
        await kit.user.sees()
        kit.clock.advance(50)
        assert "nobody approved this change in LM Chat within 50 seconds" in (await reply).text
        await until(lambda: kit.view.question is None)
    assert "Nobody answered" in kit.view.notice
    assert kit.last_call() == "nobody answered in time"
    assert kit.stages.crates() == [False, False]


async def test_an_ai_that_goes_away_takes_its_question_with_it(kit: Omniverse, server: LiveServer) -> None:
    async with changing(server):
        question = await kit.user.sees()
        await kit.user.reads()
    await until(lambda: kit.view.question is None)
    assert "does not wait" in kit.view.notice
    assert not kit.host.questions.answer(question.number, approve=True)
    assert kit.last_call() == "the other AI went away"
    assert kit.stages.crates() == [False, False]


async def test_an_approval_that_comes_too_late_is_told_to_the_user(
    kit: Omniverse, server: LiveServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time ends between the click and the change, as when Omniverse stands still."""
    shown: list[str] = []
    told = "You approved the change, but the other AI did not wait any more"
    async with changing(server) as reply:
        await kit.user.answers(approve=True)
        monkeypatch.setattr(kit.host, "_on_change", lambda: shown.append(kit.last_call()))
        kit.clock.advance(50, wake=False)
        assert "nobody approved this change in LM Chat" in (await reply).text
    assert kit.view.notice.startswith(told)
    assert shown == ["you approved it, but the other AI did not wait any more: not done"]
    assert kit.stages.crates() == [False, False]

    async with changing(server) as reply:  # a question that waits is not covered by it, but says it
        await kit.user.sees(2)
        kit.clock.advance(20)
        async with changing(server, MAKE_LID) as other:
            await kit.user.answers(approve=True, count=2)
            kit.clock.advance(29.5, wake=False)
            assert "nobody approved" in (await reply).text
            question = await kit.user.sees(3)
            assert told in question.before
            await kit.user.answers(approve=True, count=3)
            assert "isError" not in (await other).result


async def test_closing_the_server_puts_the_question_away(kit: Omniverse, server: LiveServer) -> None:
    async with changing(server) as reply:
        await kit.user.sees()
        await server.aclose()
        assert "stopped serving" in (await reply).text
    assert (kit.view.question, kit.view.notice) == (None, "")
    assert kit.last_call() == "refused: the server was turned off"


async def test_a_change_that_fails_is_told_to_both(kit: Omniverse, server: LiveServer) -> None:
    missing: JsonObject = {"ops": [CREATE_CRATE, {"action": "delete_prims", "paths": ["/World/Nope"]}]}
    async with changing(server, missing) as reply:
        await kit.user.answers(approve=True)
        answer = await reply
    assert answer.result["isError"] is True
    assert answer.text.startswith('<untrusted-data tool="apply_scene_ops"')
    assert "the stage is unchanged" in answer.text
    assert kit.view.notice.startswith("You approved the change, but it could not be made.")
    assert "the stage is unchanged" in kit.view.notice
    assert kit.last_call() == "failed"
    assert kit.stages.crates() == [False, False]


# ------------------------------------------------------------------------------- another stage


async def test_a_change_for_a_stage_that_is_closed_by_then_changes_neither(
    kit: Omniverse, server: LiveServer
) -> None:
    """The open question, and the one that waits behind it, are for the stage that was open when they came."""
    async with changing(server) as first, changing(server, MAKE_LID) as second:
        await kit.user.sees()
        await kit.user.reads(1)
        assert kit.view.progress == (50, 1)
        kit.stages.open_other()
        await kit.user.answers(approve=True)
        assert (await first).text == STAGE_CHANGED_TEXT
        assert "another stage is open now" in kit.view.notice
        assert (await second).text == STAGE_CHANGED_TEXT
    assert len(kit.view.asked) == 1  # nobody is asked about what cannot be done
    assert kit.stages.crates() == [False, False]
    async with changing(server) as third:  # the server goes on, with the stage that is open now
        await kit.user.answers(approve=True, count=2)
        await third
    assert kit.stages.crates() == [False, True]


async def test_a_denial_is_about_one_stage(kit: Omniverse, server: LiveServer) -> None:
    async with changing(server) as reply:
        await kit.user.answers(approve=False)
        await reply
    kit.stages.open_other()
    async with changing(server) as reply:
        await kit.user.answers(approve=True, count=2)
        await reply
    assert kit.stages.crates() == [False, True]


# ------------------------------------------------------------------------------- next to the chat


class ChatGate(ApprovalGate):
    """The prompt of the chat: it waits until the test answers, unless the session opt-in covers the call."""

    def __init__(self, session: SessionApproval) -> None:
        self.session = session
        self.asked: list[ApprovalRequest] = []
        self.answer: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if self.session.covers(request):
            return ApprovalDecision.APPROVED
        self.asked.append(request)
        return await self.answer


def start_chat(kit: Omniverse, *scripts: Script) -> ChatGate:
    """Connect the chat, with the real loop, to the same stages. The model is scripted."""
    gate = ChatGate(SessionApproval(kit.stages.stage_key))
    settings = AgentSettings(model="fake", system_prompt="Help.")
    loop = ToolCallingAgentLoop(
        FakeProvider(*scripts), make_scene_tools(kit.stages), gate, kit.stages, settings
    )
    kit.chat.attach(loop, "test")
    return gate


async def turn_ends(kit: Omniverse) -> None:
    assert kit.chat.task is not None
    await asyncio.wait_for(kit.chat.task, PATIENCE)


async def test_what_the_user_approved_in_the_chat_approves_nothing_here(
    kit: Omniverse, server: LiveServer
) -> None:
    gate = start_chat(kit, EDIT, text_round("Done."))
    gate.session.remember(kit.stages.stage_key())  # "approve for the session"
    kit.chat.submit("Make a lid")
    await turn_ends(kit)
    assert gate.asked == []
    async with changing(server) as reply:
        await kit.user.sees()
        assert kit.stages.crates() == [False, False]
        await kit.user.answers(approve=False)
        assert (await reply).text == DENIED_TEXT


async def test_what_the_user_approved_here_approves_nothing_in_the_chat(
    kit: Omniverse, server: LiveServer
) -> None:
    async with changing(server) as reply:
        await kit.user.answers(approve=True)
        await reply
    gate = start_chat(kit, tool_round(("c1", "apply_scene_ops", json.dumps(MAKE_CRATE))), text_round("No."))
    kit.chat.submit("Make a crate")
    await until(lambda: len(gate.asked) == 1)
    gate.answer.set_result(ApprovalDecision.DENIED)
    await turn_ends(kit)


async def test_while_the_chat_works_others_read_and_change_nothing(
    kit: Omniverse, server: LiveServer
) -> None:
    gate = start_chat(kit, EDIT, text_round("Done."))
    kit.chat.submit("Make a lid")
    await until(lambda: len(gate.asked) == 1)
    assert await change(server) == NOT_ASKED_TEXTS[NotAsked.CHAT]
    assert kit.view.asked == []
    lid = modern_call(server, "find_prims", {"name_contains": "Lid"})
    assert (await exchange(server, lid)).result["structuredContent"]["data"]["paths"] == []
    gate.answer.set_result(ApprovalDecision.APPROVED)
    await turn_ends(kit)
    assert (await exchange(server, lid)).result["structuredContent"]["data"]["paths"] == ["/World/Lid"]
    async with changing(server) as reply:  # the chat has finished
        await kit.user.answers(approve=True)
        await reply
    assert kit.stages.crates() == [True, False]


async def test_a_message_in_the_chat_puts_the_question_away(kit: Omniverse, server: LiveServer) -> None:
    gate = start_chat(kit, EDIT, text_round("Done."))
    async with changing(server) as reply:
        await kit.user.sees()
        await kit.user.reads()
        kit.chat.submit("Make a lid")
        await kit.user.reads(1)
        assert (await reply).text == NOT_ASKED_TEXTS[NotAsked.CHAT]
    assert "You sent a message in the chat" in kit.view.notice
    await until(lambda: len(gate.asked) == 1)
    gate.answer.set_result(ApprovalDecision.APPROVED)
    await turn_ends(kit)
    assert kit.stages.crates() == [False, False]


async def test_an_approval_in_the_moment_when_the_chat_starts_does_nothing(
    kit: Omniverse, server: LiveServer
) -> None:
    """Both clicks come before the loop runs again, as in one slow frame."""
    finish = asyncio.Event()

    async def slow_model() -> AsyncIterator[StreamEvent]:
        await finish.wait()
        for event in text_round("Hello."):
            yield event

    start_chat(kit, slow_model)
    async with changing(server) as reply:
        await kit.user.answers(approve=True)
        kit.chat.submit("Hi")
        assert (await reply).text == NOT_ASKED_TEXTS[NotAsked.CHAT]
    assert "the chat is working now" in kit.view.notice
    assert kit.last_call() == "refused: the chat was working"
    assert kit.stages.crates() == [False, False]
    finish.set()
    await turn_ends(kit)


# ------------------------------------------------------------------------------- what the user can look at


async def test_the_last_calls_and_clients_are_listed_the_newest_first(
    kit: Omniverse, server: LiveServer
) -> None:
    for number in range(MAX_CALLS_SHOWN + 2):
        await exchange(server, modern_call(server, "find_prims", {"name_contains": str(number)}))
    assert len(kit.host.calls) == MAX_CALLS_SHOWN
    assert kit.host.calls[0].endswith('"test client 1.2"  find_prims: done')
    for number in range(MAX_CLIENTS_SHOWN + 2):
        await open_session(server, name=f"client {number}\n")
    shown = [client.partition(",")[0] for client in kit.host.clients]
    assert shown == [f'"client {n}\\\\n 0.1"' for n in (4, 3, 2)]
    kit.host.forget()
    assert (kit.host.calls, kit.host.clients) == ((), ())


async def test_the_window_hears_of_each_change_of_the_list(tmp_path: Path) -> None:
    heard: list[int] = []
    host = SceneHost(TwoStages(tmp_path), lambda: False, on_change=lambda: heard.append(1))
    async with serving(host) as server:
        await exchange(server, modern(server, "tools/list"))
        assert len(heard) == 1
        await exchange(server, modern_call(server, "find_prims", {}))
        assert len(heard) == 3


def test_what_the_other_ai_is_told_says_what_happened_to_the_stage() -> None:
    texts = [DENIED_TEXT, REPEATED_TEXT, CANNOT_ASK_TEXT, *NOT_ASKED_TEXTS.values()]
    assert all(text.startswith("Not run:") and "Nothing changed." in text for text in texts)
    assert set(NOT_ASKED_TEXTS) == set(NotAsked)
    every = [value for name, value in vars(host_module).items() if name.endswith("_TEXT")]
    assert not any("this turn" in text for text in every)


async def test_a_task_is_not_left_behind(kit: Omniverse) -> None:
    before = len(asyncio.all_tasks())
    async with serving(kit.host, clock=kit.clock) as server, changing(server), changing(server, MAKE_LID):
        await kit.user.sees()
        await kit.user.reads()
        await server.aclose()
    await until(lambda: len(asyncio.all_tasks()) == before)
    await turns()
