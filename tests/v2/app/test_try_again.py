# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The button "Try again" of a failed turn: what is sent, what the chat keeps, and the cards (LMCHAT-133).

The controller, the agent loop, the session manager and the files are the real ones, as in ``test_chat.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import AgentEvent, AgentLoop, ToolCallStarted, TurnEndReason, TurnFinished
from orlandodorival.lm_chat.agent._conversation import AGAIN_NOTE
from orlandodorival.lm_chat.app.chat import END_NOTICES, ChatController
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.problems import Problem, Retry
from orlandodorival.lm_chat.domain import (
    Message,
    ProviderErrorKind,
    Role,
    StreamError,
    TextDelta,
    ToolCall,
    ToolEffect,
)

from ..agent.fakes import FakeTool, Script, text_round, tool_round
from .test_chat import EDIT, TIMEOUT_S, App, Hang, RecordingView

DOWN = StreamError(ProviderErrorKind.NETWORK, "cannot reach localhost:1234 (ClientConnectorError)")
READ = tool_round(("r1", "look", "{}"))
A = Message.user("Make a cube")
DONE = Message.assistant("Done.")


@pytest.fixture
def app(tmp_path: Path) -> App:
    return App(tmp_path / "sessions")


def _tools() -> list[FakeTool]:
    return [
        FakeTool("edit", ToolEffect.WRITE, output="applied 1 op(s) as one undo step"),
        FakeTool("look", output="/World"),
    ]


def _card(app: App) -> Problem:
    """The only card that is there."""
    (problem,) = app.view.problems
    assert app.controller.problems == (problem,)
    return problem


async def _try_again(app: App, typed: str = "") -> None:
    """Click on "Try again", with ``typed`` in the prompt, and wait for the turn. The prompt stays."""
    before = app.controller.task
    assert app.controller.try_again(_card(app), typed) == typed
    task = app.controller.task
    assert task is not None
    assert task is not before
    await asyncio.wait_for(task, TIMEOUT_S)


def _roles(messages: Sequence[Message]) -> str:
    return "".join(message.role.value[0] for message in messages)


# A turn that changed nothing


@pytest.mark.parametrize("before_the_error", [[], [READ]], ids=["at once", "after a read"])
async def test_the_message_goes_again_and_the_chat_has_it_once(
    app: App, before_the_error: list[Script]
) -> None:
    first = [text_round("Hello.")]
    provider = app.connect(
        *first, *before_the_error, [DOWN], *before_the_error, text_round("Done."), tools=_tools()
    )
    await app.chat("Hi")
    await app.chat("Make a cube")
    card = _card(app)
    assert (card.fix, card.retry, card.note) == (Tab.MODEL, Retry.MESSAGE, "")
    assert app.controller.history[2] == A
    assert app.controller.status == "Ready. test-model"

    await _try_again(app, typed="something else")
    assert app.view.problems == ()
    history = app.controller.history
    assert _roles(history) == "ua" + "u" + "at" * len(before_the_error) + "a"
    assert history[2] == A
    assert history[-1] == DONE
    # The request is what it would have been without the failed turn.
    sent = provider.requests[len(before_the_error) + 2].messages
    assert sent[1:] == (Message.user("Hi"), Message.assistant("Hello."), A)
    assert [what for kind, what in app.view.transcript if kind == "user"] == ["Hi", A.content, A.content]
    assert app.view.again == [False, False, True]
    assert app.saved(app.sessions.current.id) == history


async def test_it_can_fail_again_and_again(app: App) -> None:
    app.connect([DOWN], [DOWN], [DOWN], text_round("Done."))
    await app.chat("Make a cube")
    for _ in range(2):
        await _try_again(app)
        assert app.controller.history == (A,)
    await _try_again(app)
    assert app.controller.history == (A, DONE)


async def test_a_declined_turn_is_sent_again_whole(app: App) -> None:
    """Nothing of it goes with the messages after it, so its place is free."""
    refusal = StreamError(ProviderErrorKind.REFUSAL, "the model declined this request")
    provider = app.connect([refusal], text_round("Done."))
    await app.chat("Make a cube")
    assert app.controller.history[0].unsent
    assert _card(app).fix is None
    await _try_again(app)
    assert provider.requests[1].messages[1:] == (A,)
    assert app.controller.history == (A, DONE)


# A turn that changed something


async def test_a_change_is_not_made_twice(app: App) -> None:
    """The model gets the failed turn with its call and its result, and is told that the call ran."""
    tools = _tools()
    provider = app.connect(EDIT, [DOWN], text_round("Done."), tools=tools)
    await app.chat("Make a cube")
    assert "had already changed the stage before the error" in _card(app).note

    await _try_again(app)
    assert len(tools[0].calls) == 1
    *earlier, again = provider.requests[-1].messages[1:]
    assert _roles(earlier) == "uat"
    assert earlier[0] == A
    assert earlier[-1].tool_result is not None
    assert earlier[-1].tool_result.content == "applied 1 op(s) as one undo step"
    assert again.role is Role.USER
    assert again.content == f"{A.content}\n\n{AGAIN_NOTE}\n- edit: applied 1 op(s) as one undo step"

    # The note is only in that request: neither the chat, nor the window, nor the file, nor the next one.
    history = app.controller.history
    assert _roles(history) == "uat" + "ua"
    assert history[3:] == (A, DONE)
    assert [what for kind, what in app.view.transcript if kind == "user"] == [A.content, A.content]
    assert AGAIN_NOTE not in repr(app.saved(app.sessions.current.id))
    provider = app.connect(text_round("Yes."))
    await app.chat("Is it there?")
    assert AGAIN_NOTE not in repr(provider.requests[0].messages)


async def test_each_try_tells_what_all_the_earlier_ones_changed(app: App) -> None:
    tools = _tools()
    second = tool_round(("c2", "edit", "{}"))
    provider = app.connect(EDIT, [DOWN], [DOWN], second, [DOWN], text_round("Done."), tools=tools)
    await app.chat("Make a cube")
    await _try_again(app)  # it changes nothing
    assert "had already changed the stage" in _card(app).note  # an earlier try did
    assert _roles(app.controller.history) == "uat" + "u"
    await _try_again(app)  # it changes something more
    assert _roles(app.controller.history) == "uat" + "uat"
    await _try_again(app)
    assert _roles(app.controller.history) == "uat" + "uat" + "ua"
    notes = [
        str(r.messages[-1].content).count("- edit:") for r in provider.requests if r.messages[-1].content
    ]
    assert notes == [0, 1, 1, 2]
    assert len(tools[0].calls) == 2


async def test_a_change_of_a_turn_that_a_bug_ended_is_told_too(app: App) -> None:
    """That turn left no message, so the note is all that the model hears of it."""

    class Breaks(AgentLoop):
        async def run_turn(
            self, history: Sequence[Message], user_message: Message
        ) -> AsyncIterator[AgentEvent]:
            yield ToolCallStarted(ToolCall("c1", "edit", "{}"), ToolEffect.WRITE)
            raise RuntimeError("a bug")

    app.controller.attach(Breaks(), "broken")
    await app.chat("Make a cube")
    card = _card(app)
    assert (card.fix, card.retry) == (None, Retry.MESSAGE)
    assert "had already changed the stage" in card.note
    assert app.controller.history == ()
    assert app.controller.status == "Error."
    provider = app.connect(READ, [DOWN], text_round("Done."), tools=_tools())
    for _ in range(2):  # also after a try that only reads, and fails too
        assert "had already changed the stage" in _card(app).note
        await _try_again(app)
        assert "- edit: it did not end well, and it may have changed something" in str(
            provider.requests[-1].messages
        )
    assert app.controller.history == (A, DONE)


async def test_stop_while_it_is_sent_again_keeps_what_the_chat_had(app: App) -> None:
    hang = Hang()
    app.connect(EDIT, [DOWN], hang, text_round("Yes."), tools=_tools())
    await app.chat("Make a cube")
    history = app.controller.history
    assert app.controller.try_again(_card(app)) == ""
    task = app.controller.task
    assert task is not None
    await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    app.controller.stop()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert app.controller.history == history
    assert app.view.problems == ()
    await app.chat("Is it there?")
    assert _roles(app.controller.history) == "uat" + "ua"


# When there is no such card


async def test_the_next_message_takes_the_card_away(app: App) -> None:
    app.connect([DOWN], text_round("Hello."))
    await app.chat("Make a cube")
    card = _card(app)
    await app.chat("Hi")
    assert app.view.problems == ()
    assert app.controller.history == (A, Message.user("Hi"), Message.assistant("Hello."))
    task = app.controller.task
    assert app.controller.try_again(card, "typed") == "typed"  # a click that comes too late
    assert app.controller.task is task


async def test_a_late_click_on_an_old_card_does_not_send_another_message(app: App) -> None:
    app.connect([DOWN], [StreamError(ProviderErrorKind.SERVER, "HTTP 500", 500)], text_round("Hello."))
    await app.chat("Make a cube")
    old = _card(app)
    await app.chat("Delete it")
    assert _card(app) != old
    task = app.controller.task
    assert app.controller.try_again(old, "typed") == "typed"
    assert app.controller.task is task


@pytest.mark.parametrize("action", ["new", "open", "delete it"])
async def test_another_chat_has_no_card(app: App, action: str) -> None:
    other = app.another_chat((Message.user("Other"), Message.assistant("Chat.")))
    app.controller.refresh_sessions()
    app.connect([DOWN])
    await app.chat("Make a cube")
    card = _card(app)
    assert app.act(action, other)
    assert app.view.problems == app.controller.problems == ()
    history, task = app.controller.history, app.controller.task
    assert app.controller.try_again(card) == ""
    assert (app.controller.history, app.controller.task) == (history, task)


async def test_nothing_is_sent_twice_while_something_runs(app: App) -> None:
    hang = Hang()
    app.connect([DOWN], hang)
    await app.chat("Make a cube")
    card = _card(app)
    assert app.controller.try_again(card) == ""
    task = app.controller.task
    assert app.controller.try_again(card) == ""  # a double click
    assert app.controller.task is task
    assert task is not None
    await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    assert app.view.problems == ()  # none during a turn
    app.controller.stop()
    await asyncio.gather(task, return_exceptions=True)


async def test_a_chat_that_was_saved_meanwhile_only_grows(app: App) -> None:
    """Opening another chat saved the failed turn, and then that chat could not be opened."""
    other = app.another_chat((Message.user("Other"), Message.assistant("Chat.")))
    app.controller.refresh_sessions()
    app.connect([DOWN], text_round("Done."))
    await app.chat("Make a cube")
    (app.folder / f"{other}.jsonl").write_text("not a chat", encoding="utf-8")
    assert not app.controller.open_session(other)
    assert app.saved(app.sessions.current.id) == (A,)
    await _try_again(app)
    assert app.controller.history == app.saved(app.sessions.current.id) == (A, A, DONE)
    assert app.view.again == [False, False]  # the file has both, so the window shows both too


# The end of a turn


async def test_a_limit_is_a_card_without_try_again(app: App) -> None:
    app.connect(*[tool_round((f"r{n}", "look", "{}")) for n in range(8)], text_round("So far."))
    await app.chat("Look at all of it")
    card = _card(app)
    assert (card.fix, card.retry) == (Tab.LIMITS, Retry.NOTHING)
    assert card.detail in END_NOTICES.values()
    assert app.controller.status == "Ready. test-model"


async def test_a_view_that_cannot_draw_a_card_says_it_in_the_chat(tmp_path: Path) -> None:
    app = App(tmp_path / "sessions")
    app.start(RecordingView("show_problems"))
    app.connect([DOWN], text_round("Hello."))
    await app.chat("Make a cube")
    assert [str(notice).split(":")[0] for notice in app.view.notices()] == [
        "Nobody answered at the server of the model"
    ]
    await app.chat("Hi")


async def test_a_view_that_is_bound_later_gets_the_cards(app: App) -> None:
    app.connect([DOWN])
    await app.chat("Make a cube")
    late = RecordingView()
    app.controller.bind_view(late)
    assert late.problems == app.view.problems != ()


async def test_without_saved_chats_it_works_the_same(app: App) -> None:
    controller, view = ChatController(None), RecordingView()
    controller.bind_view(view)
    app.controller, app.view = controller, view
    app.connect([DOWN], EDIT, [DOWN], text_round("Done."), tools=_tools())
    await app.chat("Make a cube")
    await _try_again(app)
    await _try_again(app)
    assert _roles(controller.history) == "uat" + "ua"


async def test_a_turn_that_ends_well_has_no_card(app: App) -> None:
    app.connect(text_round("Hello."))
    await app.chat("Hi")
    end = app.view.events()[-1]
    assert isinstance(end, TurnFinished)
    assert end.reason is TurnEndReason.COMPLETED
    assert app.view.problems == ()
    assert any(isinstance(event, TextDelta) for event in app.view.events())
