# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.terminal``: the approval gate's policies, the line reader and text cleaning."""

from __future__ import annotations

import asyncio
import io
import threading

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRequest
from orlandodorival.lm_chat.cli.terminal import ApprovalPolicy, LineReader, TerminalApprovalGate, clean, short
from orlandodorival.lm_chat.domain import ToolEffect

WRITE = ApprovalRequest(
    "c1", "apply_scene_ops", ToolEffect.WRITE, "1 scene op(s):\n- create_prim /World/Crate", "{}"
)
EXTERNAL = ApprovalRequest("c2", "run_python", ToolEffect.EXTERNAL, "print('hi')", "{}")

Decisions = list[tuple[str, ApprovalDecision, str]]


def _gate(
    answers: str = "",
    *,
    interactive: bool = True,
    policy: ApprovalPolicy = ApprovalPolicy.ASK,
) -> tuple[TerminalApprovalGate, io.StringIO, Decisions]:
    out = io.StringIO()
    seen: Decisions = []

    def record(request: ApprovalRequest, decision: ApprovalDecision, source: str) -> None:
        seen.append((request.call_id, decision, source))

    gate = TerminalApprovalGate(
        LineReader(io.StringIO(answers)), out, interactive=interactive, policy=policy, on_decision=record
    )
    return gate, out, seen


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
    assert await gate.request(WRITE) is ApprovalDecision.DENIED
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED
    assert [s[2] for s in seen] == ["no_terminal", "no_terminal"]
    assert "pass --approve-writes" in out.getvalue()
    assert "Approve?" not in out.getvalue()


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
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED


async def test_deny_all_never_asks() -> None:
    gate, out, seen = _gate("y\n", policy=ApprovalPolicy.DENY_ALL)
    assert await gate.request(WRITE) is ApprovalDecision.DENIED
    assert await gate.request(EXTERNAL) is ApprovalDecision.DENIED
    assert [s[2] for s in seen] == ["policy", "policy"]
    assert "--deny-all" in out.getvalue()


async def test_prompt_text_from_the_model_is_cleaned() -> None:
    request = ApprovalRequest(
        "c3", "apply\x1b[2Jscene_ops", ToolEffect.WRITE, "line\x1b]0;evil\x07 one", "{}"
    )
    gate, out, _seen = _gate("n\n")
    await gate.request(request)
    assert "\x1b" not in out.getvalue()
    assert "\x07" not in out.getvalue()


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
    assert clean("a\x1b[31mb\tc\nd\x9b") == "a[31mb\tc\nd"
    assert short("  many   spaces\nand lines ") == "many spaces and lines"
    long = short("x" * 500, limit=20)
    assert len(long) == 20
    assert long.endswith("...")
