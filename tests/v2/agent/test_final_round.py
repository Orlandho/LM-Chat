# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The last request of a turn whose budget ran out: its notice on each provider, and no answer."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentSettings,
    CutBy,
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent._raw_calls import is_only_raw_calls
from orlandodorival.lm_chat.agent.events import CUT_TEXTS, NO_ANSWER_TEXT, UNSENT_TEXT, answer_notice
from orlandodorival.lm_chat.agent.tool_calling_loop import FINAL_ROUND_NOTICE
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    Message,
    ReasoningBlock,
    StreamEvent,
    ToolCall,
    ToolEffect,
    ToolExecutionError,
)
from orlandodorival.lm_chat.providers import ChatRequest, anthropic, gemini, openai_compat

from .fakes import FakeGate, FakeProvider, FakeTool, error_round, text_round, tool_round

USER = Message.user("which prims have a mass?")
HISTORY = (Message.user("hi"), Message.assistant("hello"))
GEMMA_CALL = '<|tool_call>call:describe_prim{path:<|"|>/World/Payload<|"|>}<tool_call|>'
HERMES_CALL = '<tool_call>\n{"name": "describe_prim", "arguments": {"path": "/World"}}\n</tool_call>'
QWEN_CALL = (
    "<tool_call>\n<function=describe_prim>\n<parameter=path>\n/World\n</parameter>\n</function>\n</tool_call>"
)


async def _run(
    *rounds: list[StreamEvent], budgets: AgentBudgets | None = None, output: str = "mass = 0.5"
) -> tuple[TurnFinished, list[ChatRequest]]:
    """One turn with ``describe_prim`` (READ), ``failing`` (READ) and ``fetch`` (EXTERNAL)."""
    tools = [
        FakeTool("describe_prim", output=output),
        FakeTool("failing", error=ToolExecutionError("no such prim")),
        FakeTool("fetch", ToolEffect.EXTERNAL, output="page"),
    ]
    provider = FakeProvider(*rounds)
    settings = AgentSettings("m", "You are LM-Chat.", budgets=budgets or AgentBudgets(max_tool_rounds=1))
    loop = ToolCallingAgentLoop(provider, tools, FakeGate(), None, settings)
    events = [event async for event in loop.run_turn(HISTORY, USER)]
    end = events[-1]
    assert isinstance(end, TurnFinished)
    return end, provider.requests


TWO_CALLS = tool_round(("c1", "describe_prim", '{"path": "/A"}'), ("c2", "describe_prim", '{"path": "/B"}'))


# The notice ------------------------------------------------------------------------------


async def test_only_the_last_request_has_the_notice_and_the_turn_does_not_keep_it() -> None:
    end, requests = await _run(
        tool_round(("c1", "describe_prim", "{}")),
        tool_round(("c2", "describe_prim", "{}")),
        text_round("0.5"),
        budgets=AgentBudgets(max_tool_rounds=2),
    )

    assert [r.closing_note for r in requests] == ["", "", FINAL_ROUND_NOTICE]
    assert requests[2].tools == ()
    assert FINAL_ROUND_NOTICE not in repr(end.new_messages)
    assert requests[2].messages[1:] == (*HISTORY, *end.new_messages[:-1])
    assert not end.no_answer


async def test_a_turn_inside_its_budget_never_has_the_notice() -> None:
    _, requests = await _run(
        tool_round(("c1", "describe_prim", "{}")), text_round("ok"), budgets=AgentBudgets()
    )
    assert FINAL_ROUND_NOTICE not in repr(requests)


async def test_the_repair_budget_sends_the_notice_too() -> None:
    end, requests = await _run(
        tool_round(("c1", "no_such_tool", "{}")), text_round("sorry"), budgets=AgentBudgets(max_repairs=0)
    )
    assert end.reason is TurnEndReason.REPAIR_BUDGET_EXHAUSTED
    assert requests[-1].closing_note == FINAL_ROUND_NOTICE


@pytest.mark.parametrize("tool", ["describe_prim", "failing", "fetch"])
async def test_no_provider_gets_the_notice_inside_a_tool_result(tool: str) -> None:
    _, requests = await _run(tool_round(("c1", tool, "{}")), text_round("ok"))
    result = requests[-1].messages[-1].tool_result
    assert result is not None

    block = anthropic.build_body(requests[-1])["messages"][-1]["content"][0]
    part = gemini.build_body(requests[-1])["contents"][-1]["parts"][0]
    message = openai_compat.build_body(requests[-1])["messages"][-1]
    assert (block["type"], block["content"]) == ("tool_result", result.content)
    assert block.get("is_error", False) is (tool == "failing")
    key = "error" if tool == "failing" else "output"
    assert part["functionResponse"]["response"] == {key: result.content}
    assert message == {"role": "tool", "tool_call_id": "c1", "content": result.content}
    assert FINAL_ROUND_NOTICE not in result.content


async def test_openai_compatible_final_request_adds_no_message_and_answers_every_call() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    body = openai_compat.build_body(requests[-1])

    messages: list[dict[str, Any]] = body["messages"]
    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "user", "assistant", "tool", "tool",
    ]  # fmt: skip
    assert [call["id"] for call in messages[4]["tool_calls"]] == [m["tool_call_id"] for m in messages[5:]]
    assert [m["content"] for m in messages[5:]] == ["mass = 0.5", "mass = 0.5"]
    first = openai_compat.build_body(requests[0])["messages"][0]["content"]
    assert messages[0]["content"] == f"{first}\n\n{FINAL_ROUND_NOTICE}"
    assert repr(messages).count(FINAL_ROUND_NOTICE) == 1
    assert "tools" not in body


async def test_openai_compatible_final_request_keeps_the_strict_order_of_roles() -> None:
    """The rule of Mistral's templates: tool calls and results aside, user and assistant alternate."""
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    messages: list[dict[str, Any]] = openai_compat.build_body(requests[-1])["messages"]
    turns = [m["role"] for m in messages[1:] if m["role"] != "tool" and "tool_calls" not in m]
    assert turns == ["user", "assistant", "user"]
    assert "system" not in [m["role"] for m in messages[1:]]


async def test_openai_compatible_final_request_without_a_system_message_gets_one() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    final = replace(requests[-1], messages=requests[-1].messages[1:])
    messages: list[dict[str, Any]] = openai_compat.build_body(final)["messages"]
    assert messages[0] == {"role": "system", "content": FINAL_ROUND_NOTICE}
    assert [m["role"] for m in messages[1:]] == [m.role.value for m in final.messages]


async def test_anthropic_final_request_alternates_roles_and_answers_every_call() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    body = anthropic.build_body(requests[-1])

    messages: list[dict[str, Any]] = body["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    blocks: list[dict[str, Any]] = messages[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "tool_result", "text"]
    assert [b["tool_use_id"] for b in blocks[:2]] == ["c1", "c2"]
    assert blocks[2] == {"type": "text", "text": FINAL_ROUND_NOTICE}
    assert repr(body).count(FINAL_ROUND_NOTICE) == 1
    assert body["tool_choice"] == {"type": "none"}


async def test_anthropic_final_request_keeps_the_tools_and_the_thinking_of_the_turn() -> None:
    call = ToolCall("c1", "describe_prim", "{}")
    thought = Message.assistant("", tool_calls=(call,), reasoning=(ReasoningBlock("", "sig-1"),))
    _, requests = await _run([Done(thought, FinishReason.TOOL_CALLS)], text_round("ok"))
    first, final = (anthropic.build_body(request) for request in requests)

    assert final["tools"] == first["tools"]
    assert final["system"] == first["system"]
    assert final["messages"][: len(first["messages"])] == first["messages"]
    assert "tool_choice" not in first
    assert final["tool_choice"] == {"type": "none"}
    assert final["messages"][-2]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}


async def test_other_providers_get_the_same_final_request_with_or_without_closed_tools() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    final = requests[-1]
    assert [spec.name for spec in final.closed_tools] == ["describe_prim", "failing", "fetch"]
    without = replace(final, closed_tools=())
    assert openai_compat.build_body(final) == openai_compat.build_body(without)
    assert gemini.build_body(final) == gemini.build_body(without)


async def test_gemini_final_request_has_one_response_per_call_and_no_text_part() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    body = gemini.build_body(requests[-1])

    contents: list[dict[str, Any]] = body["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert sum("functionCall" in part for part in contents[-2]["parts"]) == 2
    parts: list[dict[str, Any]] = contents[-1]["parts"]
    assert [list(part) for part in parts] == [["functionResponse"], ["functionResponse"]]
    assert [part["functionResponse"]["response"] for part in parts] == [{"output": "mass = 0.5"}] * 2
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}
    first = gemini.build_body(requests[0])["systemInstruction"]["parts"][0]["text"]
    assert body["systemInstruction"] == {"parts": [{"text": f"{first}\n\n{FINAL_ROUND_NOTICE}"}]}


# No answer -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [GEMMA_CALL, HERMES_CALL, QWEN_CALL, "", " \n"])
async def test_a_final_round_without_an_answer_says_so_and_keeps_the_text(text: str) -> None:
    end, _ = await _run(tool_round(("c1", "describe_prim", "{}")), text_round(text))
    assert end.reason is TurnEndReason.TOOL_BUDGET_EXHAUSTED
    assert end.no_answer
    assert end.new_messages[-1] == Message.assistant(text)


async def test_a_dropped_call_in_the_final_round_without_text_is_no_answer() -> None:
    again = tool_round(("c2", "describe_prim", "{}"))
    end, _ = await _run(tool_round(("c1", "describe_prim", "{}")), again)
    assert end.no_answer
    assert end.new_messages[-1] == Message.assistant("")


@pytest.mark.parametrize("text", ["The mass", ""])
async def test_a_cut_answer_of_the_final_round_says_why(text: str) -> None:
    cut: list[StreamEvent] = [Done(Message.assistant(text), FinishReason.REFUSAL)]
    end, _ = await _run(tool_round(("c1", "describe_prim", "{}")), cut)
    assert (end.reason, end.cut_by) == (TurnEndReason.TOOL_BUDGET_EXHAUSTED, CutBy.CONTENT_FILTER)
    expected = CUT_TEXTS[CutBy.CONTENT_FILTER]
    assert answer_notice(end) == (expected if text else f"{NO_ANSWER_TEXT} {expected} {UNSENT_TEXT}")


async def test_a_turn_that_ends_early_on_a_raw_call_is_no_answer_but_an_empty_one_is_accepted() -> None:
    raw, requests = await _run(text_round(GEMMA_CALL))
    assert (raw.reason, raw.no_answer, len(requests)) == (TurnEndReason.COMPLETED, True, 1)
    silent, _ = await _run(tool_round(("c1", "describe_prim", "{}")), text_round(""), budgets=AgentBudgets())
    assert (silent.reason, silent.no_answer) == (TurnEndReason.COMPLETED, False)


async def test_a_provider_error_is_reported_as_such_only() -> None:
    end, _ = await _run(tool_round(("c1", "describe_prim", "{}")), error_round())
    assert (end.reason, end.no_answer) == (TurnEndReason.PROVIDER_ERROR, False)


TOOLS = {"describe_prim": 1, "find_prims": 1}


@pytest.mark.parametrize(
    "text",
    [
        GEMMA_CALL,
        f"\n {GEMMA_CALL}\n",
        GEMMA_CALL + GEMMA_CALL,
        f"{HERMES_CALL}\n{GEMMA_CALL}",
        QWEN_CALL,
    ],
)
def test_text_that_is_only_calls_is_recognized(text: str) -> None:
    assert is_only_raw_calls(text, TOOLS)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Payload_Blue has a mass of 0.5.",
        f"The model wrote {GEMMA_CALL}",
        f"{GEMMA_CALL} is how Gemma calls a tool.",
        f"{GEMMA_CALL}\nPayload_Blue: 0.5\n{GEMMA_CALL}",
        f"`{GEMMA_CALL}`",
        f"```\n{HERMES_CALL}\n```",
        GEMMA_CALL.replace("describe_prim", "other_tool"),
        GEMMA_CALL.removesuffix("<tool_call|>"),
        '{"name": "describe_prim", "arguments": {}}',
        "<tool_call></tool_call>",
    ],
)
def test_any_other_text_is_an_answer(text: str) -> None:
    assert not is_only_raw_calls(text, TOOLS)


def test_a_long_text_with_an_unclosed_call_is_an_answer() -> None:
    text = GEMMA_CALL * 10_000 + "<|tool_call>call:describe_prim{" + "} " * 10_000
    assert not is_only_raw_calls(text, TOOLS)
