# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The question in the chat window: what it says, which clicks count, and when it goes away (LMCHAT-132).

``Glass`` is where Kit has ``kit.window.ChatWindow``: a test says where the card is. The clock moves only when
a test says so. The executor, the tools and the approval for the session are the real ones.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from orlandodorival.lm_chat.agent import (
    ApprovalDecision,
    ApprovalRequest,
    CallReport,
    DecidedBy,
    OutcomeKind,
    ReadyCall,
    SessionApproval,
    StageChanges,
    ToolExecutor,
    ToolOutcome,
)
from orlandodorival.lm_chat.agent.tool_executor import STAGE_CHANGED_TEXT
from orlandodorival.lm_chat.app import window_approval
from orlandodorival.lm_chat.app.chat import THINKING
from orlandodorival.lm_chat.app.window_approval import (
    GUARD_TICKS,
    TICK_SECONDS,
    WAITING,
    Question,
    QuestionView,
    Sight,
    WindowApproval,
    question_about,
    status_while_asking,
)
from orlandodorival.lm_chat.domain import JsonObject, OldValue, SceneOp, ToolCall, ToolEffect
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.run_python import ExecutionOutcome, RunPythonTool
from orlandodorival.lm_chat.tools.scene_ops import MAX_OPS_PER_BATCH, OP_TOOLS
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..agent.fakes import FakeTool, LoopClock
from ..live_server.host_support import between_frames, turns
from ..live_server.support import PATIENCE, ManualClock, until
from ..tools.fake_scene import FakeScene

APPROVED, DENIED, AUTO_DENIED = (
    ApprovalDecision.APPROVED,
    ApprovalDecision.DENIED,
    ApprovalDecision.AUTO_DENIED,
)
WRITE, EXTERNAL = ToolEffect.WRITE, ToolEffect.EXTERNAL
MOVE: JsonObject = {"action": "set_transform", "path": "/World/Table", "translate": [0, 85, 0]}
DELETE: JsonObject = {"action": "delete_prims", "paths": ["/World/Old", "/World/Lamp"]}
CODE_EDIT: JsonObject = {
    "action": "set_attribute",
    "path": "/World/Graph/Node",
    "name": "inputs:script",
    "value": "print(1)",
}
HERE = (300.0, 500.0)


def batch(*ops: JsonObject) -> str:
    return json.dumps({"ops": [*ops]})


def edit(*ops: JsonObject, must_ask: str = "") -> ApprovalRequest:
    return ApprovalRequest(
        "c1", "apply_scene_ops", WRITE, "the preview", batch(*(ops or (MOVE,))), must_ask, on_stage=True
    )


CODE = ApprovalRequest("c2", "run_python", EXTERNAL, "the code", '{"code": "x"}', on_stage=True)
MCP_CALL = ApprovalRequest("c3", "mcp__files__write", EXTERNAL, "Call tool", '{"a": 1}')


class Glass(QuestionView):
    """What the window would show, and where. ``broken`` names the methods that raise, as omni.ui can."""

    def __init__(self) -> None:
        self.broken: set[str] = set()
        self.question: Question | None = None
        self.asked: list[Question] = []
        self.sight = Sight(HERE, height=200.0, room=400.0)
        self.ready = self.out_of_sight = False
        self.scrolls: list[bool] = []

    def _check(self, name: str) -> None:
        if name in self.broken:
            raise TypeError(f"{name} refused")

    def show_question(self, question: Question) -> None:
        self.question = question  # half of it can be there already when omni.ui refuses the rest
        self._check("show_question")
        self.asked.append(question)
        self.ready = self.out_of_sight = False

    def question_sight(self) -> Sight:
        self._check("question_sight")
        return self.sight

    def update_question(self, *, ready: bool, out_of_sight: bool) -> None:
        self._check("update_question")
        self.ready, self.out_of_sight = ready, out_of_sight

    def scroll_to_question(self, *, end: bool) -> None:
        self.scrolls.append(end)

    def hide_question(self) -> None:
        self.question = None
        self._check("hide_question")


class Desk:
    """The gate, the window, the user, and the stage that is open."""

    def __init__(self) -> None:
        self.stage: object = 1
        self.session = SessionApproval(lambda: self.stage)
        self.clock = ManualClock()
        self.glass = Glass()
        self.gate = WindowApproval(self.session, self.clock)
        self.gate.bind_view(self.glass)
        self.told: list[DecidedBy] = []

    async def ask(self, request: ApprovalRequest | None = None) -> ApprovalDecision:
        async with asyncio.timeout(PATIENCE):
            return await self.gate.request(replace(request or edit(), tell=self.told.append))

    @asynccontextmanager
    async def asking(
        self, request: ApprovalRequest | None = None
    ) -> AsyncGenerator[asyncio.Task[ApprovalDecision]]:
        """A call waits for the answer, and its card is on the screen."""
        count = len(self.glass.asked) + 1
        task = asyncio.create_task(self.ask(request))
        try:
            await until(lambda: len(self.glass.asked) == count)
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def looks(self, count: int = GUARD_TICKS) -> None:
        for _ in range(count):
            await turns()
            self.clock.advance(TICK_SECONDS)
        await turns()

    @property
    def number(self) -> int:
        return self.glass.asked[-1].number

    def click(self, *, approve: bool = True, remember: bool = False, number: int = 0) -> bool:
        """As omni.ui calls it: no loop is running then."""
        with between_frames():
            return self.gate.click(number or self.number, approve=approve, remember=remember)


@pytest.fixture
async def desk() -> Desk:
    return Desk()


# ------------------------------------------------------------------------------- what it says


def test_a_batch_has_a_line_for_each_change_and_says_which_ones_delete() -> None:
    question = question_about(
        7, edit(MOVE, DELETE, CODE_EDIT, must_ask="it does that (op 3)"), approved_in_advance=False
    )
    assert question.number == 7
    assert question.title == "Approve 3 changes?"
    assert question.changes == (
        "Set /World/Table: translate to (0, 85, 0)",
        "Delete, with everything inside: /World/Old, /World/Lamp",
        "Set /World/Graph/Node: inputs:script to 'print(1)'",
    )
    assert question.about == (
        "With deletions (2). apply_scene_ops: changes the open stage. The whole batch is one undo step."
    )
    assert question.reason == "Look closely: it does that (op 3)."
    assert question.detail == ""
    assert json.loads(question.arguments) == {"ops": [MOVE, DELETE, CODE_EDIT]}
    assert question.offers_session


def test_every_change_of_the_longest_batch_is_there() -> None:
    ops: list[JsonObject] = [{**MOVE, "path": f"/World/Table_{n}"} for n in range(MAX_OPS_PER_BATCH)]
    question = question_about(1, edit(*ops), approved_in_advance=False)
    assert question.title == f"Approve {MAX_OPS_PER_BATCH} changes?"
    assert [change.split(":")[0] for change in question.changes] == [f"Set {op['path']}" for op in ops]


@pytest.mark.parametrize("ops", [(MOVE,), (DELETE,), (DELETE, DELETE)])
def test_deletions_are_named_at_the_top_only_among_other_changes(ops: Sequence[JsonObject]) -> None:
    question = question_about(1, edit(*ops), approved_in_advance=False)
    assert question.title == ("Approve 1 change?" if len(ops) == 1 else "Approve 2 changes?")
    assert question.about.startswith("apply_scene_ops: ")


@pytest.mark.parametrize(
    ("request_", "title"), [(CODE, "Run this Python code?"), (MCP_CALL, "Approve this call?")]
)
def test_code_and_calls_of_other_tools_are_shown_whole(request_: ApprovalRequest, title: str) -> None:
    question = question_about(1, request_, approved_in_advance=True)
    assert (question.title, question.changes, question.detail) == (title, (), request_.summary)
    assert question.about.startswith(
        f"{request_.tool_name}: may act beyond the stage, with every right of the"
    )
    assert question.about.endswith("Its output is untrusted data.")
    assert not question.offers_session
    assert question.reason == ""


@pytest.mark.parametrize("tool", OP_TOOLS)
@pytest.mark.parametrize("arguments", ["{}", '{"ops": []}', "not JSON", "[1]", batch({"action": "explode"})])
def test_a_change_that_has_no_operations_shows_the_preview(arguments: str, tool: str) -> None:
    request = replace(edit(), tool_name=tool, arguments_json=arguments)
    question = question_about(1, request, approved_in_advance=False)
    assert (question.title, question.changes, question.detail) == ("Approve this change?", (), "the preview")
    assert question.offers_session


FALL: JsonObject = {"action": "set_physics", "path": "/World/Ball", "body": "dynamic"}
SLIDE: JsonObject = {
    "action": "animate",
    "path": "/World/Table",
    "name": "translate",
    "keys": [{"time": 0, "value": [0, 0, 0]}, {"time": 2, "value": [0, 85, 0]}],
}
HINGE: JsonObject = {"action": "add_joint", "path": "/World/H", "joint": "hinge", "body1": "/World/Ball"}
OPEN: JsonObject = {
    "action": "react",
    "path": "/World/Door",
    "watch": "/World/Ball",
    "distance": 2,
    "name": "visibility",
    "value": "invisible",
}


def test_what_makes_the_scene_move_has_a_line_for_each_change_too() -> None:
    motion = replace(edit(SLIDE, FALL, DELETE, HINGE, OPEN), tool_name="apply_motion_ops")
    question = question_about(1, motion, approved_in_advance=False)
    assert question.title == "Approve 5 changes?"
    assert question.about == (
        "With deletions (3). apply_motion_ops: changes the open stage. The whole batch is one undo step."
    )
    assert question.changes == (
        "Animate /World/Table: translate (0, 0, 0) at 0 s, (0, 85, 0) at 2 s",
        "Make /World/Ball a dynamic body: it falls, and others push it",
        "Delete, with everything inside: /World/Old, /World/Lamp",
        "Join /World/Ball to the world with a hinge joint at /World/H, axis up",
        "Make /World/Door react: while /World/Ball is within 2 of its first place, its visibility goes to "
        "'invisible' in 1 s, and then back",
    )
    assert (question.detail, question.reason, question.offers_session) == ("", "", True)
    one = question_about(1, replace(motion, arguments_json=batch(FALL)), approved_in_advance=True)
    assert (one.title, one.offers_session) == ("Approve 1 change?", False)


@pytest.mark.parametrize("in_advance", [False, True])
def test_playing_the_scene_says_that_nothing_stays_changed(in_advance: bool) -> None:
    preview = "Play the scene for 5 seconds and stop it.\nIt also turns on the physics engine."
    request = ApprovalRequest("c4", "play_scene", WRITE, preview, "{}", on_stage=True)
    question = question_about(1, request, approved_in_advance=in_advance)
    assert (question.title, question.changes, question.detail) == ("Play the scene?", (), preview)
    about = "play_scene: uses the buttons of the timeline. It changes nothing in the file of the scene."
    assert question.about == about
    assert question.offers_session is not in_advance


@pytest.mark.parametrize(
    ("arguments", "title"),
    [
        ('{"action": "test"}', "Play the scene?"),
        ('{"action": "start"}', "Play the scene?"),
        ('{"action": "pause"}', "Pause the scene?"),
        ('{"action": "stop"}', "Stop the scene?"),
        ('{"action": "fly"}', "Play the scene?"),
        ("{", "Play the scene?"),
    ],
)
def test_the_title_names_the_button_that_is_pressed(arguments: str, title: str) -> None:
    request = ApprovalRequest("c6", "play_scene", WRITE, "", arguments, on_stage=True)
    assert question_about(1, request, approved_in_advance=False).title == title


@pytest.mark.parametrize(
    ("tool", "title"),
    [
        ("add_scene_script", "Keep this program in the scene?"),
        ("run_scene_program", "Run the program of this scene?"),  # one that came with the file
    ],
)
def test_a_program_of_the_scene_is_shown_whole_as_any_code(tool: str, title: str) -> None:
    code = "\n".join(f"line_{number}()" for number in range(500))
    request = ApprovalRequest("c5", tool, EXTERNAL, code, '{"path": "/World/Logic"}', on_stage=True)
    question = question_about(1, request, approved_in_advance=True)
    assert (question.title, question.changes, question.detail) == (title, (), code)
    assert question.about.startswith(f"{tool}: may act beyond the stage, with every right of the Kit process")
    assert not question.offers_session
    assert question.reason == ""


def test_the_reason_says_so_when_changes_are_approved_in_advance() -> None:
    question = question_about(1, edit(must_ask="it names another machine (op 1)"), approved_in_advance=True)
    assert question.reason == (
        "Stage changes are approved in advance, but this one always asks: it names another machine (op 1)."
    )
    assert not question.offers_session


def test_hidden_characters_are_escapes_in_the_changes_and_in_the_arguments() -> None:
    hidden = "\N{RIGHT-TO-LEFT OVERRIDE}"
    value: JsonObject = {**CODE_EDIT, "value": f"a{hidden}b\nc"}
    path: JsonObject = {**MOVE, "path": f"/World/a{hidden}b"}  # which is not in quotes
    question = question_about(1, edit(value, path), approved_in_advance=False)
    for text in (*question.changes, question.arguments):
        assert "\\u202e" in text
        assert hidden not in text
    assert not any("\n" in change for change in question.changes)  # so it cannot pass for the next one


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        (None, ""),
        (APPROVED, "Another question. You approved the one before."),
        (DENIED, "Another question. You denied the one before."),
    ],
)
def test_the_card_says_that_it_is_not_the_one_that_was_just_answered(
    answer: ApprovalDecision | None, text: str
) -> None:
    for request in (edit(), CODE):
        assert (
            question_about(2, replace(request, last_answer=answer), approved_in_advance=False).before == text
        )


def test_the_status_says_that_it_waits_and_what_else_there_is_to_say() -> None:
    assert status_while_asking(THINKING) == status_while_asking("") == WAITING
    refused = "Stop the running turn to start a new chat."
    assert status_while_asking(refused) == f"{WAITING} {refused}"


# ------------------------------------------------------------------------------- clicks


@pytest.mark.parametrize("approve", [True, False])
async def test_a_click_counts_once_the_card_stood_still_for_half_a_second(desk: Desk, approve: bool) -> None:
    async with desk.asking() as task:
        assert not desk.click(approve=approve)
        await desk.looks(GUARD_TICKS - 1)
        assert not desk.glass.ready
        assert not desk.click(approve=approve)
        await desk.looks(1)
        assert desk.glass.ready
        assert not task.done()
        assert desk.click(approve=approve)
        assert await task is (APPROVED if approve else DENIED)
    assert desk.told == [DecidedBy.USER]
    assert desk.glass.question is None
    assert desk.gate.pending is None


async def test_a_card_that_moves_takes_no_click_until_it_stands_still_again(desk: Desk) -> None:
    """A line comes above it, and Approve is where the user was about to click on something else."""
    async with desk.asking() as task:
        await desk.looks()
        desk.glass.sight = replace(desk.glass.sight, at=(300.0, 530.0))
        assert not desk.click()  # also before the next look
        await desk.looks(1)
        assert not desk.glass.ready
        assert not desk.click()
        await desk.looks(1)
        assert desk.click()
        assert await task is APPROVED


async def test_less_than_a_point_is_no_move_but_it_does_not_add_up(desk: Desk) -> None:
    async with desk.asking():
        for y, counts in [(500.0, False), (500.6, True), (499.5, True), (501.2, False), (501.8, True)]:
            desk.glass.sight = replace(desk.glass.sight, at=(300.0, y))
            await desk.looks(1)
            assert desk.gate.takes_clicks(desk.number) is counts, y


async def test_a_click_from_the_time_that_omniverse_stood_still_does_not_count(desk: Desk) -> None:
    async with desk.asking():
        await turns()
        desk.clock.advance(20, wake=False)
        assert not desk.click()
        desk.clock.advance(0)  # the loop runs again, and the first look is late
        await turns()
        assert not desk.click()
        await desk.looks(1)
        assert desk.click()


async def test_nor_does_it_when_omniverse_stood_still_after_the_first_look(desk: Desk) -> None:
    """The second look comes together with the clicks of that time."""
    async with desk.asking():
        await desk.looks(1)
        desk.clock.advance(6)
        await turns()
        assert not desk.glass.ready
        assert not desk.click()
        await desk.looks(1)
        assert desk.click()


async def test_the_user_can_answer_where_every_look_comes_late(desk: Desk) -> None:
    """Omniverse draws one frame in a second. One more look is enough, also after the card moved."""
    async with desk.asking():
        await turns()
        for y in (500.0, 530.0):
            desk.glass.sight = replace(desk.glass.sight, at=(300.0, y))
            for counts in (False, False, True):
                desk.clock.advance(1)
                await turns()
                assert desk.gate.takes_clicks(desk.number) is counts, y
        desk.clock.advance(6)  # who read it meanwhile can click at once
        await turns()
        assert desk.click()


async def test_a_card_that_cannot_be_seen_takes_no_click(desk: Desk) -> None:
    """The window shows something else in its place, such as the settings."""
    async with desk.asking():
        await desk.looks()
        desk.glass.sight = replace(desk.glass.sight, at=None)
        assert not desk.click()
        await desk.looks(4)
        assert not desk.glass.ready
        desk.glass.sight = replace(desk.glass.sight, at=HERE)  # it is back where it was
        assert not desk.click()
        await desk.looks()
        assert desk.click()


async def test_a_click_for_an_earlier_question_does_nothing(desk: Desk) -> None:
    async with desk.asking() as first:
        await desk.looks()
        old = desk.number
        assert desk.click(approve=False)
        assert await first is DENIED
    async with desk.asking() as second:
        await desk.looks()
        assert not desk.click(number=old)
        assert not second.done()
        assert desk.click()
        assert not desk.click(approve=False)  # the second click of a double click
        assert await second is APPROVED


async def test_the_box_for_the_session_takes_no_early_click_either(desk: Desk) -> None:
    async with desk.asking():
        assert not desk.gate.takes_clicks(desk.number)
        await desk.looks()
        assert desk.gate.takes_clicks(desk.number)
        assert not desk.gate.takes_clicks(desk.number + 1)


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("request_", [edit(), CODE], ids=["edit", "code"])
async def test_only_an_approved_change_is_remembered(
    desk: Desk, request_: ApprovalRequest, approve: bool
) -> None:
    async with desk.asking(request_) as task:
        await desk.looks()
        assert desk.click(approve=approve, remember=True)
        await task
    assert desk.gate.remembers_writes is (approve and request_.effect is WRITE)


async def test_the_approval_for_the_session_is_not_for_a_stage_that_opens_after_the_click(desk: Desk) -> None:
    async with desk.asking() as task:
        await desk.looks()
        assert desk.click(remember=True)
        desk.stage = 2  # before the loop runs again
        assert await task is APPROVED  # the executor looks at the stage once more
    assert not desk.gate.remembers_writes


async def test_a_remembered_change_asks_no_more_but_one_with_a_reason_does(desk: Desk) -> None:
    async with desk.asking() as task:
        await desk.looks()
        assert desk.click(remember=True)
        await task
    assert await desk.ask() is APPROVED
    async with desk.asking(edit(must_ask="it sets code (op 1)")):
        assert not desk.glass.asked[-1].offers_session
        assert "approved in advance" in desk.glass.asked[-1].reason
    assert len(desk.glass.asked) == 2


# ------------------------------------------------------------------------------- in sight


async def test_the_card_is_scrolled_to_once_more_when_its_height_is_known(desk: Desk) -> None:
    """And not again after that: the user can go and read what is above it."""
    async with desk.asking():
        assert desk.glass.scrolls == []  # ``show_question`` does the first one
        await desk.looks(4)
        assert desk.glass.scrolls == [False]


WIDE, NARROW, LOW = (480.0, 640.0), (320.0, 640.0), (320.0, 400.0)


async def test_the_card_comes_back_when_the_window_or_the_card_changes_its_size(desk: Desk) -> None:
    """Its texts take more lines then, and push the buttons out of sight."""
    glass = desk.glass
    glass.sight = replace(glass.sight, window=WIDE)
    async with desk.asking():
        await desk.looks()
        assert glass.scrolls == [False]
        for step, window in enumerate((NARROW, LOW), start=2):  # while the user drags the edge of the window
            glass.sight = replace(glass.sight, window=window, height=150.0 * step, below=100.0)
            await desk.looks(1)
            assert glass.scrolls == [False] * step
            assert not glass.out_of_sight  # it is on its way
        glass.sight = replace(glass.sight, height=500.0, below=0.0)
        await desk.looks(1)
        glass.sight = replace(glass.sight, height=380.0, below=80.0)  # the raw arguments
        await desk.looks(1)
        assert glass.scrolls == [False] * 4
        await desk.looks(3)
        assert len(glass.scrolls) == 4


async def test_who_reads_something_else_is_not_brought_back_to_the_card(desk: Desk) -> None:
    glass = desk.glass
    glass.sight = replace(glass.sight, window=WIDE)
    async with desk.asking():
        await desk.looks()
        glass.sight = replace(glass.sight, below=300.0)
        await desk.looks(1)
        glass.sight = replace(glass.sight, below=360.0, height=260.0, window=NARROW)
        await desk.looks(1)
        assert glass.scrolls == [False]
        assert glass.out_of_sight


async def test_a_card_that_is_too_high_stays_at_its_start_or_where_the_user_took_it(desk: Desk) -> None:
    glass = desk.glass
    glass.sight = Sight(HERE, below=512.0, height=900.0, room=400.0, window=WIDE)
    async with desk.asking():
        await desk.looks()
        assert glass.scrolls == [False]
        assert glass.out_of_sight  # there is more to read, and "Show it" leads there
        glass.sight = replace(glass.sight, below=1100.0, height=1400.0, window=NARROW)
        await desk.looks(1)
        assert glass.scrolls == [False, False]
        # "Show it" comes and goes while the user reads down to the buttons, which changes the room.
        for below, room in ((1012.0, 394.0), (500.0, 394.0), (0.0, 394.0), (6.0, 400.0)):
            glass.sight = replace(glass.sight, below=below, room=room)
            await desk.looks(1)
        glass.sight = replace(glass.sight, below=0.0, height=1500.0)  # more of the raw arguments
        await desk.looks(1)
        assert glass.scrolls == [False, False]
        glass.sight = replace(glass.sight, below=400.0, window=LOW)
        await desk.looks(1)
        assert glass.scrolls == [False, False, True]  # the user had read it, and was at the buttons


async def test_a_card_that_nearly_fits_shows_its_start_when_the_window_gets_narrower(desk: Desk) -> None:
    """Its buttons were in sight too, but the user did not go there."""
    glass = desk.glass
    glass.sight = Sight(HERE, height=406.0, room=400.0, window=WIDE)
    async with desk.asking():
        await desk.looks()
        glass.sight = replace(glass.sight, below=300.0, height=700.0, window=NARROW)
        await desk.looks(1)
        assert glass.scrolls == [False, False]


async def test_the_card_comes_back_into_sight_after_the_settings(desk: Desk) -> None:
    """The user changed the size of the window there."""
    glass = desk.glass
    glass.sight = there = replace(glass.sight, window=WIDE)
    async with desk.asking():
        await desk.looks()
        glass.sight = Sight(None, window=NARROW)
        await desk.looks(2)
        assert glass.scrolls == [False]
        glass.sight = replace(there, window=NARROW, height=300.0, below=120.0)
        await desk.looks(1)
        assert glass.scrolls == [False, False]


@pytest.mark.parametrize(("below", "out"), [(0.0, False), (12.0, False), (20.0, True), (2000.0, True)])
async def test_the_way_back_is_there_while_the_buttons_are_out_of_sight(
    desk: Desk, below: float, out: bool
) -> None:
    async with desk.asking():
        desk.glass.sight = replace(desk.glass.sight, below=below)
        await desk.looks(1)
        assert desk.glass.out_of_sight is out


@pytest.mark.parametrize(
    ("height", "below", "to_the_buttons"),
    [
        (200.0, 2000.0, False),  # out of sight
        (200.0, 100.0, False),  # half of it can be seen
        (900.0, 500.0, True),  # higher than the window, which shows its start
        (900.0, 300.0, True),  # and its middle
        (900.0, 700.0, False),  # the first half of what fits
    ],
)
async def test_the_way_back_leads_to_the_start_first(
    desk: Desk, height: float, below: float, to_the_buttons: bool
) -> None:
    async with desk.asking():
        await desk.looks(1)
        desk.glass.sight = replace(desk.glass.sight, height=height, below=below)
        desk.gate.lead_back()
        assert desk.glass.scrolls[-1] is to_the_buttons
    count = len(desk.glass.scrolls)
    desk.gate.lead_back()  # no question any more
    assert len(desk.glass.scrolls) == count


# ------------------------------------------------------------------------------- when it goes away


async def test_closing_the_window_says_no(desk: Desk) -> None:
    async with desk.asking() as task:
        desk.glass.sight = Sight(None, closed=True)
        await desk.looks(1)
        assert await task is DENIED
    assert desk.told == [DecidedBy.USER]


@pytest.mark.parametrize("request_", [edit(), CODE, MCP_CALL], ids=["edit", "code", "MCP"])
async def test_a_question_about_the_stage_goes_away_when_another_one_is_open(
    desk: Desk, request_: ApprovalRequest
) -> None:
    async with desk.asking(request_) as task:
        await desk.looks()
        desk.stage = 2
        await desk.looks(1)
        assert task.done() is request_.on_stage
        if request_.on_stage:
            assert await task is AUTO_DENIED
            assert desk.told == [DecidedBy.NOBODY]
            assert desk.glass.question is None


@pytest.mark.parametrize("request_", [edit(), CODE, MCP_CALL], ids=["edit", "code", "MCP"])
@pytest.mark.parametrize("what", ["changes refused", "Python off"])
async def test_a_question_goes_away_when_the_settings_come_to_refuse_its_call(
    desk: Desk, request_: ApprovalRequest, what: str
) -> None:
    """The user went to the settings of the window while it waited."""
    async with desk.asking(request_) as task:
        await desk.looks()
        if what == "changes refused":
            by = DecidedBy.SETTING_DENY_ALL
            desk.session.allow_less(StageChanges.DENY_ALL, chosen=True, python_off=False)
        else:
            by = DecidedBy.SETTING_PYTHON_OFF
            desk.session.allow_less(StageChanges.ASK, chosen=False, python_off=True)
        await desk.looks(1)
        assert task.done() is (what == "changes refused" or request_ is CODE)
        if task.done():
            assert await task is AUTO_DENIED
            assert desk.told == [by]
            assert desk.glass.question is None


async def test_a_yes_does_not_count_after_the_settings_refused(desk: Desk) -> None:
    """Also before the next look at the card, and with the box for the session."""
    async with desk.asking() as task:
        await desk.looks()
        desk.session.allow_less(StageChanges.DENY_ALL, chosen=True, python_off=False)
        assert desk.click(remember=True)
        assert await task is AUTO_DENIED
    assert desk.told == [DecidedBy.SETTING_DENY_ALL]
    desk.session.follow(StageChanges.ASK)
    assert not desk.session.active


async def test_a_question_that_is_cancelled_goes_away_and_the_next_one_comes(desk: Desk) -> None:
    async with desk.asking() as task:
        second = asyncio.create_task(desk.ask(CODE))
        await turns()
        assert len(desk.glass.asked) == 1  # one at a time
        await desk.looks()
        task.cancel()
        await until(lambda: len(desk.glass.asked) == 2)
        assert desk.gate.pending is not None
        assert desk.gate.pending.tool_name == "run_python"
        assert not desk.click()  # it came up just now, in the place of the first
        await desk.looks()
        assert desk.click()
        assert await second is APPROVED
    assert desk.glass.question is None


async def test_closing_denies_what_is_open_and_what_comes(desk: Desk) -> None:
    async with desk.asking() as task:
        await desk.looks()
        desk.gate.close()
        assert desk.glass.question is None  # at once: the loop may not run again
        assert not desk.click()
        assert await task is DENIED
        assert await desk.ask() is DENIED
    assert desk.told == [DecidedBy.NOBODY] * 2
    assert len(desk.glass.asked) == 1


async def test_without_a_window_nothing_is_asked(desk: Desk) -> None:
    async with desk.asking() as task:
        desk.gate.bind_view(None)
        assert await task is AUTO_DENIED
    assert await desk.ask() is AUTO_DENIED
    assert len(desk.glass.asked) == 1


async def test_the_settings_answer_before_the_question(desk: Desk) -> None:
    desk.session.follow(StageChanges.DENY_ALL)
    assert await desk.ask() is AUTO_DENIED
    desk.session.follow(StageChanges.APPROVE_WRITES)
    assert await desk.ask() is APPROVED
    assert desk.told == [DecidedBy.SETTING_DENY_ALL, DecidedBy.SETTING_APPROVE_WRITES]
    assert desk.glass.asked == []


@pytest.mark.parametrize("name", ["show_question", "question_sight", "update_question"])
async def test_a_card_that_cannot_be_drawn_approves_nothing_and_does_not_stay(desk: Desk, name: str) -> None:
    desk.glass.broken = {name}
    task = asyncio.create_task(desk.ask())
    await desk.looks()
    with pytest.raises(TypeError, match=name):
        await task
    assert desk.glass.question is None
    assert desk.gate.pending is None


async def test_a_question_that_cannot_be_put_into_words_does_not_stay_open(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(op: SceneOp) -> str:
        raise TypeError(type(op).__name__)

    with monkeypatch.context() as patch:
        patch.setattr(window_approval, "describe_change", fails)
        with pytest.raises(TypeError, match="SetTransform"):
            await desk.ask()
    assert desk.gate.pending is None
    async with desk.asking() as task:  # and the next one can be asked
        await desk.looks()
        assert desk.click()
        assert await task is APPROVED


async def test_a_card_that_cannot_be_taken_away_takes_no_more_clicks(
    desk: Desk, caplog: pytest.LogCaptureFixture
) -> None:
    desk.glass.broken = {"hide_question"}
    async with desk.asking() as task:
        await desk.looks()
        assert desk.click(approve=False)
        assert await task is DENIED
    assert not desk.click()
    assert "could not take the question" in caplog.text


# ------------------------------------------------------------------------------- with the real executor


class Runner:
    """Runs what is approved, over a scene that keeps what it was told."""

    def __init__(self, desk: Desk, *more: Tool, approval_timeout_s: float | None = None) -> None:
        self.desk = desk
        self.scene = FakeScene()
        self.codes: list[str] = []
        self.reports: list[CallReport] = []
        self._executor = ToolExecutor(
            [*make_scene_tools(self.scene), RunPythonTool(self), *more],
            desk.gate,
            lambda: desk.stage,
            timeout_s=None,
            approval_timeout_s=approval_timeout_s,
            on_call=self.reports.append,
        )

    def execute(self, code: str) -> ExecutionOutcome:
        self.codes.append(code)
        return ExecutionOutcome("ran\n", None, 0.0)

    async def call(self, name: str, arguments: str) -> ToolOutcome:
        prepared = await self._executor.prepare(ToolCall("c1", name, arguments), self._executor.new_scope())
        return await prepared.run() if isinstance(prepared, ReadyCall) else prepared

    @asynccontextmanager
    async def calling(self, name: str, arguments: str) -> AsyncGenerator[asyncio.Task[ToolOutcome]]:
        task = asyncio.create_task(self.call(name, arguments))
        try:
            await until(lambda: self.desk.glass.question is not None)
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


CALLS = [("apply_scene_ops", batch(MOVE)), ("run_python", '{"code": "print(1)"}')]


@pytest.mark.parametrize(("name", "arguments"), CALLS)
async def test_the_model_hears_that_another_stage_was_opened(desk: Desk, name: str, arguments: str) -> None:
    """Nothing runs, and it is not told that the user said no."""
    runner = Runner(desk)
    async with runner.calling(name, arguments) as task:
        desk.stage = 2
        await desk.looks(1)
        outcome = await asyncio.wait_for(task, PATIENCE)
    assert (outcome.kind, outcome.text) == (OutcomeKind.STAGE_CHANGED, STAGE_CHANGED_TEXT)
    assert (runner.scene.applied, runner.codes) == ([], [])
    assert [report.decided_by for report in runner.reports] == [DecidedBy.NOBODY]


@pytest.mark.parametrize(("name", "arguments"), CALLS)
async def test_a_question_that_nobody_answers_in_time_goes_away(
    desk: Desk, monkeypatch: pytest.MonkeyPatch, name: str, arguments: str
) -> None:
    time = LoopClock(monkeypatch)
    runner = Runner(desk, approval_timeout_s=60.0)
    async with runner.calling(name, arguments) as task:
        await desk.looks()
        time.ahead = 61.0
        outcome = await asyncio.wait_for(task, PATIENCE)
        assert desk.glass.question is None
        assert not desk.click()
    assert outcome.kind is OutcomeKind.UNANSWERED
    assert (runner.scene.applied, runner.codes) == ([], [])


async def test_a_card_that_cannot_be_drawn_is_a_denial(desk: Desk) -> None:
    desk.glass.broken = {"show_question"}
    runner = Runner(desk)
    outcome = await asyncio.wait_for(runner.call(*CALLS[0]), PATIENCE)
    assert outcome.kind is OutcomeKind.DENIED
    assert runner.scene.applied == []
    assert runner.reports[0].decided_by is DecidedBy.GATE_FAILED


async def test_the_card_has_the_values_that_there_are_when_it_comes_up(desk: Desk) -> None:
    """The second question waits for the first one, whose change is made meanwhile."""
    runner = Runner(desk)
    runner.scene.before = ({"translate": OldValue((0.0, 75.0, 0.0))},)
    async with runner.calling(*CALLS[0]) as first:
        second = asyncio.create_task(runner.call("apply_scene_ops", batch({**MOVE, "translate": [0, 95, 0]})))
        await turns()
        assert len(runner.scene.read_before) == 1
        runner.scene.before = ({"translate": OldValue((0.0, 85.0, 0.0))},)
        for answered in (first, second):
            await desk.looks()
            assert desk.click()
            assert (await asyncio.wait_for(answered, PATIENCE)).kind is OutcomeKind.OK
            await turns()
    assert [question.changes for question in desk.glass.asked] == [
        ("Set /World/Table: translate (0, 75, 0) -> (0, 85, 0)",),
        ("Set /World/Table: translate (0, 85, 0) -> (0, 95, 0)",),
    ]
    assert len(runner.scene.read_before) == 2  # once for each question


async def test_nothing_is_read_for_a_change_that_is_approved_in_advance(desk: Desk) -> None:
    desk.session.remember(desk.stage)
    runner = Runner(desk)
    assert (await runner.call(*CALLS[0])).kind is OutcomeKind.OK
    assert len(runner.scene.applied) == 1
    assert runner.scene.read_before == []


async def test_what_the_card_shows_is_what_runs(desk: Desk) -> None:
    """The lines of the card come from the same text as the operations that the scene gets."""
    runner = Runner(desk)
    async with runner.calling("apply_scene_ops", batch(MOVE, DELETE)) as task:
        assert len(desk.glass.asked[-1].changes) == 2
        await desk.looks()
        assert runner.scene.applied == []
        assert desk.click()
        assert (await asyncio.wait_for(task, PATIENCE)).kind is OutcomeKind.OK
    [ops] = runner.scene.applied
    assert len(ops) == 2


async def test_a_question_about_a_server_waits_while_the_user_opens_another_stage(desk: Desk) -> None:
    tool = FakeTool(MCP_CALL.tool_name, EXTERNAL)
    runner = Runner(desk, tool)
    async with runner.calling(MCP_CALL.tool_name, "{}") as task:
        desk.stage = 2
        await desk.looks()
        assert desk.click()
        assert (await asyncio.wait_for(task, PATIENCE)).kind is OutcomeKind.OK
    assert tool.calls == [{}]
