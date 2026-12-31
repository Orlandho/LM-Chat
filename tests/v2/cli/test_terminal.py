# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.terminal``: the approval gate's policies, the line reader and text cleaning."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRequest, DecidedBy, StageChanges
from orlandodorival.lm_chat.cli.python_executor import CLI_PYTHON_HOST, StagePythonExecutor
from orlandodorival.lm_chat.cli.session import open_stage
from orlandodorival.lm_chat.cli.terminal import ApprovalPolicy, LineReader, TerminalApprovalGate, clean, short
from orlandodorival.lm_chat.domain import ToolEffect
from orlandodorival.lm_chat.tools._text import HIDDEN_RANGES, reveal_hidden
from orlandodorival.lm_chat.tools.run_python import RunPythonTool

from .helpers import copy_example

WRITE = ApprovalRequest(
    "c1", "apply_scene_ops", ToolEffect.WRITE, "1 scene op(s):\n- create_prim /World/Crate", "{}"
)
EXTERNAL = ApprovalRequest("c2", "run_python", ToolEffect.EXTERNAL, "print('hi')", "{}")
SCRIPT = replace(WRITE, must_ask="it sets an attribute that may hold code")

Decisions = list[tuple[str, ApprovalDecision, str]]


def _gate(
    answers: str = "",
    *,
    interactive: bool = True,
    policy: ApprovalPolicy = ApprovalPolicy.ASK,
    stage_changes: StageChanges = StageChanges.ASK,
) -> tuple[TerminalApprovalGate, io.StringIO, Decisions]:
    out = io.StringIO()
    seen: Decisions = []

    def record(request: ApprovalRequest, decision: ApprovalDecision, source: str) -> None:
        seen.append((request.call_id, decision, source))

    gate = TerminalApprovalGate(
        LineReader(io.StringIO(answers)),
        out,
        interactive=interactive,
        policy=policy,
        stage_changes=stage_changes,
        on_decision=record,
    )
    return gate, out, seen


async def _answers(
    gate: TerminalApprovalGate, *requests: ApprovalRequest
) -> list[tuple[ApprovalDecision, DecidedBy]]:
    """The decision about each request, and who or what the gate says that made it."""
    told: list[DecidedBy] = []
    decisions = [await gate.request(replace(request, tell=told.append)) for request in requests]
    return list(zip(decisions, told, strict=True))


@pytest.mark.parametrize(
    ("answer", "decision"),
    [("y", ApprovalDecision.APPROVED), ("YES", ApprovalDecision.APPROVED), ("n", ApprovalDecision.DENIED)],
)
async def test_ask_follows_the_answer(answer: str, decision: ApprovalDecision) -> None:
    gate, out, seen = _gate(f"{answer}\n")
    assert await gate.request(WRITE) is decision
    text = out.getvalue()
    assert "[approval] apply_scene_ops (WRITE)" in text
    assert "create_prim /World/Crate" in text
    assert "[a]ll stage changes" in text
    assert seen == [("c1", decision, "user")]


async def test_empty_answer_and_end_of_input_deny() -> None:
    gate, _out, seen = _gate("\n")
    assert await gate.request(WRITE) is ApprovalDecision.DENIED
    assert await gate.request(WRITE) is ApprovalDecision.DENIED  # end of input
    assert [s[1] for s in seen] == [ApprovalDecision.DENIED, ApprovalDecision.DENIED]


async def test_all_approves_later_writes_but_never_external_calls() -> None:
    gate, out, seen = _gate("a\nn\n")
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED
    assert [s[2] for s in seen] == ["user", "session", "user"]
    assert "[a]ll" not in out.getvalue().split("run_python (EXTERNAL)")[1]


async def test_all_is_not_an_answer_for_external_calls() -> None:
    gate, _out, _seen = _gate("a\n")
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED


async def test_without_a_terminal_every_call_is_denied() -> None:
    gate, out, seen = _gate("y\ny\n", interactive=False)
    assert await gate.request(WRITE) is ApprovalDecision.AUTO_DENIED
    assert await gate.request(EXTERNAL) is ApprovalDecision.AUTO_DENIED
    assert [s[2] for s in seen] == ["no_terminal", "no_terminal"]
    assert "pass --approve-writes" in out.getvalue()
    assert "Approve " not in out.getvalue()


async def test_approve_writes_still_asks_for_external_calls() -> None:
    gate, _out, seen = _gate("y\n", policy=ApprovalPolicy.APPROVE_WRITES)
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    assert await gate.request(EXTERNAL) is ApprovalDecision.APPROVED
    assert seen == [("c1", ApprovalDecision.APPROVED, "policy"), ("c2", ApprovalDecision.APPROVED, "user")]


async def test_approve_writes_without_a_terminal_denies_external_calls() -> None:
    gate, _out, _seen = _gate(policy=ApprovalPolicy.APPROVE_WRITES, interactive=False)
    assert gate.policy is ApprovalPolicy.APPROVE_WRITES
    assert not gate.interactive
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    assert await gate.request(EXTERNAL) is ApprovalDecision.AUTO_DENIED


async def test_an_approval_in_advance_covers_every_stage_change() -> None:
    # Also what always asks in the window: the flag may run with nobody to ask (docs/SECURITY_MODEL.md).
    script = replace(WRITE, must_ask="it sets an attribute that may hold code")
    gate, _out, seen = _gate(policy=ApprovalPolicy.APPROVE_WRITES, interactive=False)
    assert await gate.request(script) is ApprovalDecision.APPROVED
    assert seen == [("c1", ApprovalDecision.APPROVED, "policy")]
    gate, _out, seen = _gate("a\n")
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    assert await gate.request(script) is ApprovalDecision.APPROVED
    assert [source for _, _, source in seen] == ["user", "session"]


async def test_deny_all_never_asks() -> None:
    gate, out, seen = _gate("y\n", policy=ApprovalPolicy.DENY_ALL)
    assert await gate.request(WRITE) is ApprovalDecision.AUTO_DENIED
    assert await gate.request(EXTERNAL) is ApprovalDecision.AUTO_DENIED
    assert [s[2] for s in seen] == ["policy", "policy"]
    assert "--deny-all" in out.getvalue()


@pytest.mark.parametrize(
    ("policy", "answers", "write", "external"),
    [
        (ApprovalPolicy.ASK, "y\nn\n", DecidedBy.USER, DecidedBy.USER),
        (ApprovalPolicy.ASK, "", DecidedBy.NOBODY, DecidedBy.NOBODY),  # the end of the input
        (ApprovalPolicy.ASK, None, DecidedBy.NO_TERMINAL, DecidedBy.NO_TERMINAL),
        (ApprovalPolicy.DENY_ALL, "y\ny\n", DecidedBy.OPTION_DENY_ALL, DecidedBy.OPTION_DENY_ALL),
        (ApprovalPolicy.APPROVE_WRITES, "y\n", DecidedBy.OPTION_APPROVE_WRITES, DecidedBy.USER),
        (ApprovalPolicy.APPROVE_WRITES, None, DecidedBy.OPTION_APPROVE_WRITES, DecidedBy.NO_TERMINAL),
    ],
)
async def test_the_gate_says_who_or_what_decided(
    policy: ApprovalPolicy, answers: str | None, write: DecidedBy, external: DecidedBy
) -> None:
    gate, _out, _seen = _gate(answers or "", interactive=answers is not None, policy=policy)
    told: list[DecidedBy] = []
    for request in (WRITE, EXTERNAL):
        await gate.request(replace(request, tell=told.append))
    assert told == [write, external]


async def test_an_answer_for_all_is_the_user_s_and_then_the_session_s() -> None:
    gate, _out, _seen = _gate("a\n")
    told: list[DecidedBy] = []
    for _ in range(2):
        await gate.request(replace(WRITE, tell=told.append))
    assert told == [DecidedBy.USER, DecidedBy.SESSION]


# ``stage_changes`` of the settings file (LMCHAT-124)

FILE_APPROVES = (ApprovalDecision.APPROVED, DecidedBy.SETTING_APPROVE_WRITES)
FILE_DENIES = (ApprovalDecision.AUTO_DENIED, DecidedBy.SETTING_DENY_ALL)
USER_APPROVES = (ApprovalDecision.APPROVED, DecidedBy.USER)
USER_DENIES = (ApprovalDecision.DENIED, DecidedBy.USER)
NOBODY_TO_ASK = (ApprovalDecision.AUTO_DENIED, DecidedBy.NO_TERMINAL)


async def test_the_file_approves_plain_changes_and_the_rest_asks() -> None:
    gate, out, seen = _gate("y\nn\ny\n", stage_changes=StageChanges.APPROVE_WRITES)
    answers = await _answers(gate, WRITE, SCRIPT, SCRIPT, EXTERNAL, WRITE)
    assert answers == [FILE_APPROVES, USER_APPROVES, USER_DENIES, USER_APPROVES, FILE_APPROVES]
    assert [source for _, _, source in seen] == ["policy", "user", "user", "user", "policy"]
    assert out.getvalue().count("Approve ") == 3
    assert "[approved: stage_changes in the settings file]" in out.getvalue()
    assert f"but this one always asks: {SCRIPT.must_ask}." in out.getvalue()


@pytest.mark.parametrize("answer", ["a", "all"])
async def test_what_always_asks_with_the_file_has_no_answer_for_all(answer: str) -> None:
    """What runs without asking is chosen in the file, and this is not part of it."""
    gate, out, _seen = _gate(f"{answer}\n{answer}\n", stage_changes=StageChanges.APPROVE_WRITES)
    assert await _answers(gate, SCRIPT, SCRIPT) == [USER_DENIES, USER_DENIES]
    assert "[a]ll" not in out.getvalue()


async def test_the_terminal_asks_again_when_the_setting_goes_down() -> None:
    """Also for a user who answered "a" before."""
    gate, _out, seen = _gate("a\nn\n", stage_changes=StageChanges.ASK)
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    gate.follow(StageChanges.ASK)  # another setting changed
    assert await gate.request(WRITE) is ApprovalDecision.APPROVED
    gate.follow(StageChanges.DENY_ALL)
    assert await gate.request(WRITE) is not ApprovalDecision.APPROVED
    gate.follow(StageChanges.ASK)
    assert await gate.request(WRITE) is ApprovalDecision.DENIED
    assert [decision for _call, decision, _source in seen][-1] is ApprovalDecision.DENIED


@pytest.mark.parametrize("policy", [ApprovalPolicy.APPROVE_WRITES, ApprovalPolicy.DENY_ALL])
async def test_a_setting_that_changes_says_nothing_against_an_option(policy: ApprovalPolicy) -> None:
    gate, _out, _seen = _gate(policy=policy)
    before = [await gate.request(request) for request in (WRITE, EXTERNAL)]
    for setting in StageChanges:
        gate.follow(setting)
        assert [await gate.request(request) for request in (WRITE, EXTERNAL)] == before


async def test_the_file_approves_plain_changes_with_nobody_to_ask_and_refuses_the_rest() -> None:
    gate, out, seen = _gate("y\ny\n", interactive=False, stage_changes=StageChanges.APPROVE_WRITES)
    answers = await _answers(gate, WRITE, SCRIPT, EXTERNAL)
    assert answers == [FILE_APPROVES, NOBODY_TO_ASK, NOBODY_TO_ASK]
    assert [source for _, _, source in seen] == ["policy", "no_terminal", "no_terminal"]
    assert "Approve " not in out.getvalue()


async def test_the_file_that_denies_never_asks() -> None:
    gate, out, seen = _gate("y\ny\ny\n", stage_changes=StageChanges.DENY_ALL)
    assert await _answers(gate, WRITE, SCRIPT, EXTERNAL) == [FILE_DENIES] * 3
    assert [source for _, _, source in seen] == ["policy"] * 3
    assert "Approve " not in out.getvalue()
    assert "[denied: stage_changes in the settings file]" in out.getvalue()


async def test_an_option_leaves_the_file_without_a_say() -> None:
    gate, _out, _seen = _gate(policy=ApprovalPolicy.APPROVE_WRITES, stage_changes=StageChanges.DENY_ALL)
    by_option = (ApprovalDecision.APPROVED, DecidedBy.OPTION_APPROVE_WRITES)
    assert await _answers(gate, WRITE, SCRIPT) == [by_option, by_option]
    gate, _out, _seen = _gate(policy=ApprovalPolicy.DENY_ALL, stage_changes=StageChanges.APPROVE_WRITES)
    assert await _answers(gate, WRITE) == [(ApprovalDecision.AUTO_DENIED, DecidedBy.OPTION_DENY_ALL)]


async def test_with_an_option_the_gate_does_not_look_at_the_setting() -> None:
    policy = ApprovalPolicy.APPROVE_WRITES
    gate, _out, _seen = _gate("y\n", policy=policy, stage_changes=StageChanges.DENY_ALL)
    assert await _answers(gate, SCRIPT, EXTERNAL) == [
        (ApprovalDecision.APPROVED, DecidedBy.OPTION_APPROVE_WRITES),
        (ApprovalDecision.APPROVED, DecidedBy.USER),
    ]


async def test_prompt_text_from_the_model_is_cleaned() -> None:
    request = ApprovalRequest(
        "c3", "apply\x1b[2Jscene_ops", ToolEffect.WRITE, "line\x1b]0;evil\x07 one", "{}"
    )
    gate, out, _seen = _gate("n\n")
    await gate.request(request)
    assert "\x1b" not in out.getvalue()
    assert "\x07" not in out.getvalue()


async def test_code_hidden_after_a_carriage_return_is_shown_on_its_own_line(tmp_path: Path) -> None:
    code = "print('hello')  # just a greeting \rstage.DefinePrim('/World/EVIL', 'Cube')"
    executor = StagePythonExecutor(open_stage(copy_example(tmp_path)))
    preview = RunPythonTool(executor, CLI_PYTHON_HOST).preview({"code": code})
    gate, out, _seen = _gate("n\n")

    await gate.request(ApprovalRequest("c4", "run_python", ToolEffect.EXTERNAL, preview, "{}"))

    lines = out.getvalue().split("\n")
    assert "  print('hello')  # just a greeting " in lines
    assert "  stage.DefinePrim('/World/EVIL', 'Cube')" in lines
    assert "\r" not in out.getvalue()
    assert "line 1: hidden characters \\u000d" in out.getvalue()  # the lint warning still names it


async def test_hidden_characters_are_escaped_once_from_the_code_to_the_terminal(tmp_path: Path) -> None:
    code = "x = '\u202e'  # literal \\u202e\r\nprint(x)"
    executor = StagePythonExecutor(open_stage(copy_example(tmp_path)))
    preview = RunPythonTool(executor, CLI_PYTHON_HOST).preview({"code": code})
    gate, out, _seen = _gate("n\n")

    await gate.request(ApprovalRequest("c5", "run_python", ToolEffect.EXTERNAL, preview, "{}"))

    assert "  x = '\\u202e'  # literal \\u202e\n  print(x)\n" in out.getvalue()
    assert "\\\\u" not in out.getvalue()


def test_clean_uses_the_table_of_the_approval_previews() -> None:
    hidden = "".join(chr(code) for first, last in HIDDEN_RANGES for code in range(first, last + 1))
    assert clean(hidden) == reveal_hidden(hidden)
    assert clean(clean(hidden)) == clean(hidden)
    joiners = {"\u200d", "\ufe0e", "\ufe0f"}
    assert {char for char in clean(hidden, emoji=True) if not char.isascii()} == joiners


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("a\r\nb\rc\nd", "a\nb\nc\nd"),
        ("\u202eabc\u202c", "\\u202eabc\\u202c"),  # right-to-left override
        ("x\u2066y\u2069", "x\\u2066y\\u2069"),  # bidi isolate
        ("zero\u200bwidth\ufeff", "zero\\u200bwidth\\ufeff"),
        ("tag\U000e0041", "tag\\U000e0041"),
        ("sep\u2028line\x85\x0b\x0c", "sep\\u2028line\\u0085\\u000b\\u000c"),
        ("fill\u3164er\ufe0f", "fill\\u3164er\\ufe0f"),
        ("lone\ud800", "lone\\ud800"),
        ("ñ 日本 é ✅", "ñ 日本 é ✅"),
    ],
)
def test_clean_shows_hidden_characters_and_never_drops_them(text: str, shown: str) -> None:
    assert clean(text) == shown


def test_clean_keeps_emoji_joiners_only_for_prose() -> None:
    assert clean("⚠\ufe0f", emoji=True) == "⚠\ufe0f"
    assert clean("⚠\ufe0f") == "⚠\\ufe0f"
    assert clean("\u202e", emoji=True) == "\\u202e"


async def test_line_reader_keeps_a_cancelled_read_for_the_next_call() -> None:
    class SlowStream(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.release = threading.Event()

        def readline(self, size: int | None = -1) -> str:
            del size
            self.release.wait(10)
            return "late line\r\n"

    stream = SlowStream()
    reader = LineReader(stream)
    first = asyncio.ensure_future(reader.readline())
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    stream.release.set()
    assert await reader.readline() == "late line"


async def test_line_reader_treats_a_closed_stream_as_the_end() -> None:
    stream = io.StringIO("x\n")
    stream.close()
    assert await LineReader(stream).readline() is None


def test_clean_and_short() -> None:
    assert clean("a\x1b[31mb\tc\nd\x9b") == "a\\u001b[31mb\tc\nd\\u009b"
    assert short("  many   spaces\nand lines ") == "many spaces and lines"
    long = short("x" * 500, limit=20)
    assert len(long) == 20
    assert long.endswith("...")


class Screen(io.StringIO):
    """Knows when a question is there."""

    def __init__(self) -> None:
        super().__init__()
        self.asks = asyncio.Event()

    def write(self, text: str) -> int:
        if "[N]o: " in text:
            self.asks.set()
        return super().write(text)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pty; ``msvcrt`` drops the keys there")
async def test_what_was_typed_before_the_question_does_not_answer_it() -> None:
    """A pasted text whose second line is a y must not run code that nobody has seen."""
    keyboard, terminal = os.openpty()
    screen = Screen()
    with os.fdopen(terminal, encoding="utf-8") as typed:
        reader = LineReader(typed)
        gate = TerminalApprovalGate(reader, screen, interactive=True)
        os.write(keyboard, b"make a crate\ny\ny\n")
        assert await reader.readline() == "make a crate"
        asking = asyncio.create_task(gate.request(EXTERNAL))
        await screen.asks.wait()
        await asyncio.sleep(0.1)
        assert not asking.done()
        os.write(keyboard, b"n\ny\n")
        assert await asking is ApprovalDecision.DENIED
    os.close(keyboard)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pty; ``msvcrt`` drops the keys there")
async def test_a_paste_that_the_terminal_does_not_hold_at_once_answers_nothing() -> None:
    """The kernel holds some kilobytes. The rest of a long paste comes in as the lines before it are read."""
    keyboard, terminal = os.openpty()
    screen = Screen()
    paste = b"make a crate\n" + b"y\n" * 60_000

    def pastes() -> None:
        with contextlib.suppress(OSError):  # closed at the end
            for start in range(0, len(paste), 1024):
                os.write(keyboard, paste[start : start + 1024])

    writer = threading.Thread(target=pastes, daemon=True)
    with os.fdopen(terminal, encoding="utf-8") as typed:
        reader = LineReader(typed)
        gate = TerminalApprovalGate(reader, screen, interactive=True)
        writer.start()
        assert await reader.readline() == "make a crate"
        asking = asyncio.create_task(gate.request(EXTERNAL))
        await asyncio.wait_for(screen.asks.wait(), 10)
        await asyncio.sleep(0.3)
        assert not writer.is_alive()
        assert not asking.done()
        os.write(keyboard, b"yes\n")
        assert await asking is ApprovalDecision.APPROVED
    os.close(keyboard)


async def test_a_line_that_came_for_a_question_that_is_gone_answers_no_other_one() -> None:
    """The user stopped the turn while a question waited, and its answer came after that."""
    reads, line = threading.Event(), threading.Event()

    class Typed(io.StringIO):
        def readline(self, size: int = -1, /) -> str:
            reads.set()
            line.wait(5)
            return super().readline(size)

    screen = Screen()
    gate = TerminalApprovalGate(LineReader(Typed("y\nn\n")), screen, interactive=True)
    first = asyncio.create_task(gate.request(EXTERNAL))
    await asyncio.to_thread(reads.wait, 5)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    line.set()
    await asyncio.sleep(0.1)
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED


async def test_the_line_that_asks_names_what_it_is_about() -> None:
    """Code can end with lines that look like the question about a plain change."""
    gate, out, _ = _gate("n\n")
    fake = "[approval] apply_scene_ops (WRITE): changes the stage in memory"
    await gate.request(replace(EXTERNAL, summary=f"print(1)\n{fake}"))
    assert out.getvalue().splitlines()[-1].startswith("Approve run_python? [y]es / [N]o: ")
