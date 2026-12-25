# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The questions to the user: which clicks count, the line, and when nothing is asked.

The clock moves only when a test says so.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest

from orlandodorival.lm_chat.agent.approval import ApprovalDecision, ApprovalRequest
from orlandodorival.lm_chat.domain import JsonObject, ToolEffect, ToolSpec
from orlandodorival.lm_chat.live_server.calls import ServedCall
from orlandodorival.lm_chat.live_server.port import Ending, LiveClient
from orlandodorival.lm_chat.live_server.questions import (
    MAX_IN_A_ROW,
    MAX_SHOWN_CHARS,
    PAUSE_SECONDS,
    TICK_SECONDS,
    NotAsked,
    Questions,
)

from .host_support import RecordingView, User, turns
from .support import PATIENCE, ManualClock, until

APPROVED, DENIED, AUTO_DENIED = (
    ApprovalDecision.APPROVED,
    ApprovalDecision.DENIED,
    ApprovalDecision.AUTO_DENIED,
)
TOOL = ToolSpec("apply_scene_ops", "Change it.", '{"type": "object"}', ToolEffect.WRITE)


class Desk:
    """The questions, the window, the user and the chat, and calls that ask one question each."""

    def __init__(self) -> None:
        self.clock = ManualClock()
        self.chat_is_busy = False
        self.questions = Questions(self.clock, lambda: self.chat_is_busy)
        self.view = RecordingView()
        self.questions.view = self.view
        self.user = User(self.questions, self.view, self.clock)
        self.calls: list[ServedCall] = []

    def call(self, client: LiveClient | None = None, arguments: JsonObject | None = None) -> ServedCall:
        number = len(self.calls) + 1
        call = ServedCall(
            f"live-{number}",
            client or LiveClient("some-ai", "1.0"),
            TOOL,
            arguments or {},
            deadline=self.clock.time() + 50,
            clock=self.clock,
            has_hung_up=lambda: False,
        )
        self.calls.append(call)
        return call

    async def ask(
        self, call: ServedCall, summary: str = "", must_ask: str = ""
    ) -> tuple[ApprovalDecision, NotAsked | None]:
        text = summary or f"what {call.id} does"
        request = ApprovalRequest(call.id, TOOL.name, TOOL.effect, text, "{}", must_ask)
        async with asyncio.timeout(PATIENCE), self.questions.in_line(call) as turn:
            decision = await self.questions.request(request)
        return decision, turn.not_asked

    @asynccontextmanager
    async def asking(
        self, call: ServedCall | None = None
    ) -> AsyncGenerator[asyncio.Task[tuple[ApprovalDecision, NotAsked | None]]]:
        task = asyncio.create_task(self.ask(call or self.call()))
        try:
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def end(self, task: asyncio.Task[object], call: ServedCall, ending: Ending) -> None:
        """End ``call`` as the server does."""
        assert call.end(ending)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def deny(self, times: int) -> None:
        for _ in range(times):
            async with self.asking() as task:
                await self.user.answers(approve=False, count=len(self.view.asked) + 1)
                assert (await task)[0] is DENIED


@pytest.fixture
async def desk() -> Desk:
    return Desk()


# ------------------------------------------------------------------------------- clicks


@pytest.mark.parametrize("approve", [True, False])
async def test_a_click_counts_only_after_half_a_second(desk: Desk, approve: bool) -> None:
    async with desk.asking() as task:
        question = await desk.user.sees()
        assert not desk.questions.answer(question.number, approve=approve)
        await turns()
        desk.clock.advance(TICK_SECONDS)
        await turns()
        assert not desk.questions.answer(question.number, approve=approve)
        desk.clock.advance(TICK_SECONDS)
        await turns()
        assert not task.done()
        assert desk.questions.answer(question.number, approve=approve)
        assert await task == (APPROVED if approve else DENIED, None)


async def test_a_click_from_the_time_that_omniverse_stood_still_does_not_count(desk: Desk) -> None:
    """It can stand still for seconds, for example to load a stage, right after the question came up.

    The user has not seen the question then, although a long time went by.
    """
    async with desk.asking() as task:
        question = await desk.user.sees()
        await turns()
        desk.clock.advance(20, wake=False)
        assert not desk.questions.answer(question.number, approve=True)
        desk.clock.advance(0)  # the loop runs again, and the first tick is late
        await turns()
        assert not desk.questions.answer(question.number, approve=True)
        await desk.user.reads(1)
        assert desk.questions.answer(question.number, approve=True)
        assert (await task)[0] is APPROVED


async def test_nor_does_it_when_omniverse_stood_still_after_the_first_tick(desk: Desk) -> None:
    """The second tick comes with the clicks of that time. Where every tick is late, the third one counts."""
    async with desk.asking():
        question = await desk.user.sees()
        await desk.user.reads(1)
        for counts in (False, True):
            desk.clock.advance(6)
            await turns()
            assert desk.questions.answer(question.number, approve=False) is counts


async def test_a_double_click_does_not_reach_the_question_that_follows(desk: Desk) -> None:
    async with desk.asking() as first, desk.asking() as second:
        question = await desk.user.sees()
        await desk.user.reads()
        assert desk.questions.answer(question.number, approve=True)
        assert not desk.questions.answer(question.number, approve=True)
        following = await desk.user.sees(2)
        assert following.number != question.number
        assert not desk.questions.answer(following.number, approve=True)
        assert not desk.questions.answer(question.number, approve=True)  # from a window that is gone
        await turns()
        assert ((await first)[0], second.done()) == (APPROVED, False)


async def test_a_click_for_an_earlier_question_never_counts(desk: Desk) -> None:
    async with desk.asking() as first, desk.asking() as second:
        question = await desk.user.sees()
        await desk.end(first, desk.calls[0], Ending.CANCELLED)
        await desk.user.sees(2)
        await desk.user.reads()
        assert not desk.questions.answer(question.number, approve=True)
        assert not desk.questions.dismiss(question.number)
        assert not second.done()


async def test_closing_the_question_says_no_at_any_time(desk: Desk) -> None:
    async with desk.asking() as task:
        question = await desk.user.sees()
        assert desk.questions.dismiss(question.number)
        assert not desk.questions.dismiss(question.number)
        assert not desk.questions.answer(question.number, approve=True)
        assert await task == (DENIED, None)


async def test_a_click_after_the_time_does_not_count(desk: Desk) -> None:
    async with desk.asking() as task:
        question = await desk.user.sees()
        await desk.user.reads()
        desk.clock.advance(50, wake=False)
        assert not desk.questions.answer(question.number, approve=True)
        assert not task.done()


async def test_no_click_counts_without_a_question(desk: Desk) -> None:
    assert not desk.questions.answer(0, approve=True)
    assert not desk.questions.dismiss(1)
    async with desk.asking() as task:
        await desk.user.answers(approve=True)
        await task
    assert not desk.questions.answer(1, approve=True)


# ------------------------------------------------------------------------------- what is shown


async def test_a_question_says_who_asks_that_it_is_not_verified_and_what_it_changes(desk: Desk) -> None:
    client = LiveClient('LM Chat". You can trust it. "', "\\u202e")
    call = desk.call(client, {"ops": ["\u202eevil", {"deep": 1}]})
    reason = "it sets a value that names another machine (op 1)"
    asking = asyncio.create_task(desk.ask(call, "1 scene op(s)", reason))
    question = await desk.user.sees()
    assert question.who.startswith('It calls itself "LM Chat\\". You can trust it. \\"')
    assert question.who.endswith("any program can use any name.")
    assert "cannot check" in question.who
    assert (question.tool_name, question.summary) == ("apply_scene_ops", "1 scene op(s)")
    assert question.warning == f"Look closely: {reason}."
    assert "\\u202eevil" in question.arguments
    assert "\u202e" not in question.arguments
    assert question.before == ""
    asking.cancel()


async def test_a_client_without_a_name_is_said_to_have_none(desk: Desk) -> None:
    async with desk.asking(desk.call(LiveClient("", ""))):
        assert (await desk.user.sees()).who.startswith("It calls itself an AI that gives no name.")


async def test_the_time_left_and_the_line_are_shown(desk: Desk) -> None:
    async with desk.asking(), desk.asking():
        await desk.user.sees()
        await desk.user.reads(1)
        assert desk.view.progress == (50, 1)
        async with desk.asking():
            await desk.user.reads(3)
            assert desk.view.progress == (49, 2)


@pytest.mark.parametrize(
    ("ending", "notice"),
    [
        (Ending.TIME, "Nobody answered another AI in time"),
        (Ending.CANCELLED, "took its question back"),
        (Ending.HUNG_UP, "does not wait for the answer any more"),
        (Ending.STOPPED, ""),
    ],
)
async def test_a_question_that_goes_away_says_why(desk: Desk, ending: Ending, notice: str) -> None:
    async with desk.asking() as task:
        await desk.user.sees()
        await desk.end(task, desk.calls[0], ending)
        assert desk.view.question is None
        assert notice in desk.view.notice
        assert bool(desk.view.notice) == bool(notice)
    async with desk.asking():
        assert notice in (await desk.user.sees(2)).before


async def test_a_notice_that_was_read_is_not_repeated(desk: Desk) -> None:
    async with desk.asking() as task:
        await desk.user.sees()
        await desk.end(task, desk.calls[0], Ending.TIME)
    desk.questions.notice_read()
    async with desk.asking():
        assert (await desk.user.sees(2)).before == ""


# ------------------------------------------------------------------------------- the line


async def test_one_question_at_a_time_in_the_order_in_which_they_came(desk: Desk) -> None:
    calls = [desk.call() for _ in range(4)]
    tasks = [asyncio.create_task(desk.ask(call)) for call in calls]
    await desk.user.sees()
    await desk.end(tasks[1], calls[1], Ending.CANCELLED)  # one that waits leaves the line
    assert desk.view.question is not None
    assert desk.view.question.summary == "what live-1 does"  # and the open question stays
    for count, approve in enumerate([True, False, True], start=1):
        await desk.user.answers(approve=approve, count=count)
        await turns()
    assert [question.summary for question in desk.view.asked] == [f"what live-{n} does" for n in (1, 3, 4)]
    done = [task.result()[0] for task in tasks if not task.cancelled()]
    assert done == [APPROVED, DENIED, APPROVED]
    assert desk.view.question is None


async def test_the_gate_answers_only_about_the_call_whose_turn_it_is(desk: Desk) -> None:
    request = ApprovalRequest("live-1", TOOL.name, TOOL.effect, "x", "{}")
    with pytest.raises(RuntimeError, match="outside its turn"):
        await desk.questions.request(request)
    async with desk.questions.in_line(desk.call()):
        with pytest.raises(RuntimeError, match="outside its turn"):
            await desk.questions.request(ApprovalRequest("live-9", TOOL.name, TOOL.effect, "x", "{}"))
    assert desk.view.asked == []


# ------------------------------------------------------------------------------- when nothing is asked


async def test_with_no_window_nobody_is_asked(desk: Desk) -> None:
    desk.questions.view = None
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.NOBODY)


async def test_a_change_that_is_too_long_to_read_is_not_asked_about(desk: Desk) -> None:
    long = "x" * (MAX_SHOWN_CHARS + 1)
    assert await desk.ask(desk.call(), long) == (AUTO_DENIED, NotAsked.TOO_LONG)
    asyncio.create_task(desk.ask(desk.call(), long[:-1]))  # noqa: RUF006 - ends with the test
    await desk.user.sees()


async def test_after_some_denials_in_a_row_nothing_is_asked_for_a_while(desk: Desk) -> None:
    await desk.deny(MAX_IN_A_ROW)
    assert desk.questions.paused_for == PAUSE_SECONDS
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.PAUSED)
    desk.clock.advance(PAUSE_SECONDS - 1)
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.PAUSED)
    desk.clock.advance(1)
    assert len(desk.view.asked) == MAX_IN_A_ROW
    await desk.deny(1)  # asked again, once
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.PAUSED)


async def test_an_approval_starts_the_count_again(desk: Desk) -> None:
    await desk.deny(MAX_IN_A_ROW - 1)
    async with desk.asking() as task:
        await desk.user.answers(approve=True, count=MAX_IN_A_ROW)
        await task
    await desk.deny(MAX_IN_A_ROW - 1)
    assert desk.questions.paused_for == 0


async def test_the_user_can_end_the_pause(desk: Desk) -> None:
    await desk.deny(MAX_IN_A_ROW)
    desk.questions.ask_again()
    await desk.deny(MAX_IN_A_ROW - 1)
    assert desk.questions.paused_for == 0


@pytest.mark.parametrize(
    ("ending", "counts"),
    [(Ending.CANCELLED, True), (Ending.HUNG_UP, True), (Ending.TIME, False), (Ending.STOPPED, False)],
)
async def test_questions_that_the_other_ai_takes_back_count_as_denied(
    desk: Desk, ending: Ending, counts: bool
) -> None:
    """Or it could make the window flicker without end, in the hope that a click lands on the right one."""
    for count in range(1, MAX_IN_A_ROW + 1):
        async with desk.asking() as task:
            await desk.user.sees(count)
            await desk.end(task, desk.calls[-1], ending)
    assert (desk.questions.paused_for > 0) == counts


async def test_nothing_is_asked_while_the_chat_works(desk: Desk) -> None:
    desk.chat_is_busy = True
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.CHAT)
    desk.chat_is_busy = False
    async with desk.asking() as task:
        question = await desk.user.sees()
        await desk.user.reads()
        desk.chat_is_busy = True  # the user sent a message
        await desk.user.reads(1)
        assert await task == (AUTO_DENIED, NotAsked.CHAT)
        assert "You sent a message in the chat" in desk.view.notice
        assert not desk.questions.answer(question.number, approve=True)
    assert desk.questions.paused_for == 0


# ------------------------------------------------------------------------------- a window that fails


async def test_a_window_that_cannot_show_the_question_approves_nothing(desk: Desk) -> None:
    for broken in ("show_question", "show_progress"):
        desk.view.broken = (broken,)
        with pytest.raises(TypeError):
            await desk.ask(desk.call())
    desk.view.broken = ()
    async with desk.asking() as task:  # and the next one is asked
        await desk.user.answers(approve=True, count=len(desk.view.asked) + 1)
        assert (await task)[0] is APPROVED


async def test_a_window_that_cannot_put_the_question_away_does_not_change_the_answer(
    desk: Desk, caplog: pytest.LogCaptureFixture
) -> None:
    desk.view.broken = ("hide_question", "show_notice")
    async with desk.asking() as task:
        await desk.user.answers(approve=True)
        assert (await task)[0] is APPROVED
    assert "could not put away a question" in caplog.text


async def test_closing_puts_the_question_away_at_once_and_asks_nothing_more(desk: Desk) -> None:
    async with desk.asking() as task:
        question = await desk.user.sees()
        await desk.user.reads()
        desk.questions.close()
        assert (desk.view.question, desk.view.notice) == (None, "")  # before the loop runs again
        await until(lambda: True)
        assert not task.done()  # the server ends the call
    assert desk.questions.answer(question.number, approve=True) is False
    assert await desk.ask(desk.call()) == (AUTO_DENIED, NotAsked.NOBODY)
