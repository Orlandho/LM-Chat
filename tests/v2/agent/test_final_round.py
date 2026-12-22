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
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent._raw_calls import is_only_raw_calls
from orlandodorival.lm_chat.agent.tool_calling_loop import FINAL_ROUND_NOTICE, UNTRUSTED_FOOTER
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

    noted = [[FINAL_ROUND_NOTICE in repr(message) for message in r.messages] for r in requests]
    assert not any(noted[0] + noted[1])
    assert noted[2] == [False] * (len(requests[2].messages) - 1) + [True]
    assert requests[2].tools == ()
    assert FINAL_ROUND_NOTICE not in repr(end.new_messages)
    assert [m.role for m in requests[2].messages[1:]] == [m.role for m in (*HISTORY, *end.new_messages[:-1])]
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
    assert FINAL_ROUND_NOTICE in repr(requests[-1].messages[-1])


async def test_the_notice_is_outside_the_untrusted_envelope() -> None:
    _, requests = await _run(tool_round(("c1", "fetch", "{}")), text_round("ok"))
    result = requests[-1].messages[-1].tool_result
    assert result is not None
    assert result.content.endswith(f"</untrusted-data>\n{UNTRUSTED_FOOTER}\n\n{FINAL_ROUND_NOTICE}")
    assert result.trusted is False


async def test_openai_compatible_final_request_answers_every_call_and_adds_no_message() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    body = openai_compat.build_body(requests[-1])

    messages: list[dict[str, Any]] = body["messages"]
    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "user", "assistant", "tool", "tool",
    ]  # fmt: skip
    assert [call["id"] for call in messages[4]["tool_calls"]] == [m["tool_call_id"] for m in messages[5:]]
    assert messages[5]["content"] == "mass = 0.5"
    assert messages[6]["content"] == f"mass = 0.5\n\n{FINAL_ROUND_NOTICE}"
    assert "tools" not in body


async def test_anthropic_final_request_alternates_roles_and_answers_every_call() -> None:
    _, requests = await _run(TWO_CALLS, text_round("ok"))
    body = anthropic.build_body(requests[-1])

    messages: list[dict[str, Any]] = body["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    blocks: list[dict[str, Any]] = messages[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in blocks] == ["c1", "c2"]
    assert FINAL_ROUND_NOTICE not in repr(blocks[0])
    assert FINAL_ROUND_NOTICE in repr(blocks[1])
    assert FINAL_ROUND_NOTICE not in repr(body["system"])
    assert body["tool_choice"] == {"type": "none"}


async def test_anthropic_final_request_keeps_the_tools_and_the_thinking_of_the_turn() -> None:
    call = ToolCall("c1", "describe_prim", "{}")
    thought = Message.assistant("", tool_calls=(call,), reasoning=(ReasoningBlock("", "sig-1"),))
    _, requests = await _run([Done(thought, FinishReason.TOOL_CALLS)], text_round("ok"))
    first, final = (anthropic.build_body(request) for request in requests)

    assert final["tools"] == first["tools"]
    assert final["system"] == first["system"]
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
    assert parts[0]["functionResponse"]["response"] == {"output": "mass = 0.5"}
    assert parts[1]["functionResponse"]["response"] == {"output": f"mass = 0.5\n\n{FINAL_ROUND_NOTICE}"}
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}


async def test_the_notice_follows_a_failed_call_without_hiding_the_error() -> None:
    _, requests = await _run(tool_round(("c1", "failing", "{}")), text_round("ok"))
    content = f"Error: no such prim\n\n{FINAL_ROUND_NOTICE}"
    assert openai_compat.build_body(requests[-1])["messages"][-1]["content"] == content
    block = anthropic.build_body(requests[-1])["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert content in repr(block["content"]).replace("\\n", "\n")
    part = gemini.build_body(requests[-1])["contents"][-1]["parts"][0]
    assert part["functionResponse"]["response"] == {"error": content}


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
