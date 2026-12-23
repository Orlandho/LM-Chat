# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Immutability and invariants of the v2 contract types."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import typing
from typing import TYPE_CHECKING

import pytest

from orlandodorival.lm_chat.agent import AgentBudgets, AgentEvent, ApprovalRequest, TurnFinished
from orlandodorival.lm_chat.domain import (
    CreatePrim,
    DeletePrims,
    Done,
    FinishReason,
    Message,
    ReasoningDelta,
    Role,
    SetAttribute,
    SetTransform,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolArgumentError,
    ToolCall,
    ToolCallDelta,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

from .package_scan import scan

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

SCHEMA = '{"type": "object", "properties": {}}'
PURE_MODULES = [m.name for m in scan() if not m.imports_top_level("omni", "carb", "pxr")]


def _dataclasses_defined_in(module_name: str) -> list[type]:
    module = importlib.import_module(module_name)
    return [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if dataclasses.is_dataclass(obj) and obj.__module__ == module_name
    ]


@pytest.mark.parametrize("module_name", PURE_MODULES)
def test_every_dataclass_is_frozen_with_slots(module_name: str) -> None:
    for cls in _dataclasses_defined_in(module_name):
        namespace = vars(cls)
        assert namespace["__dataclass_params__"].frozen, cls.__qualname__
        assert "__slots__" in namespace, cls.__qualname__


@pytest.mark.parametrize(
    "value",
    [
        Message.user("hi"),
        ToolCall("c1", "find_prims", "{}"),
        ToolSpec("find_prims", "Find prims", SCHEMA, ToolEffect.READ),
        TextDelta("x"),
        CreatePrim("/World/Cube", "Cube"),
        AgentBudgets(),
    ],
    ids=lambda v: type(v).__name__,
)
def test_instances_reject_mutation_and_are_hashable(value: DataclassInstance) -> None:
    field_name = dataclasses.fields(value)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, field_name, None)
    hash(value)


def test_stream_event_union_is_closed() -> None:
    assert set(typing.get_args(StreamEvent)) == {TextDelta, ReasoningDelta, ToolCallDelta, Done, StreamError}
    assert TurnFinished in typing.get_args(AgentEvent)


def test_message_role_invariants() -> None:
    result = ToolResult("c1", "find_prims", "[]")
    assert Message.tool(result).tool_result is result
    with pytest.raises(ValueError):
        Message(Role.TOOL, "text")
    with pytest.raises(ValueError):
        Message(Role.USER, tool_result=result)
    with pytest.raises(ValueError):
        Message(Role.USER, tool_calls=(ToolCall("c1", "x", "{}"),))


def test_tool_call_arguments_parse_or_raise_tool_argument_error() -> None:
    assert ToolCall("c1", "x", '{"a": 1}').parse_arguments() == {"a": 1}
    assert ToolCall("c1", "x", "").parse_arguments() == {}
    with pytest.raises(ToolArgumentError):
        ToolCall("c1", "x", "{not json").parse_arguments()
    with pytest.raises(ToolArgumentError):
        ToolCall("c1", "x", "[1, 2]").parse_arguments()


def test_tool_spec_validates_name_and_schema() -> None:
    with pytest.raises(ValueError):
        ToolSpec("bad name", "", SCHEMA, ToolEffect.READ)
    with pytest.raises(ValueError):
        ToolSpec("ok", "", '{"type": "string"}', ToolEffect.READ)


def test_chat_request_allows_system_message_only_first() -> None:
    ChatRequest("m", (Message.system("s"), Message.user("u")))
    with pytest.raises(ValueError):
        ChatRequest("m", (Message.user("u"), Message.system("s")))


def test_chat_request_has_open_or_closed_tools_not_both() -> None:
    spec = ToolSpec("ok", "", SCHEMA, ToolEffect.READ)
    ChatRequest("m", (Message.user("u"),), closed_tools=(spec,))
    with pytest.raises(ValueError):
        ChatRequest("m", (Message.user("u"),), tools=(spec,), closed_tools=(spec,))


def test_a_closing_note_only_follows_a_tool_result() -> None:
    call = Message.assistant(tool_calls=(ToolCall("c1", "ok", "{}"),))
    ChatRequest("m", (Message.user("u"), call, Message.tool(ToolResult("c1", "ok", "x"))), closing_note="n")
    with pytest.raises(ValueError, match="closing_note"):
        ChatRequest("m", (Message.user("u"),), closing_note="n")


def test_done_carries_the_complete_assistant_message() -> None:
    call = ToolCall("c1", "find_prims", "{}")
    done = Done(Message.assistant("", tool_calls=(call,)), FinishReason.TOOL_CALLS)
    assert done.message.tool_calls == (call,)


def test_scene_ops_validate_paths() -> None:
    with pytest.raises(ValueError):
        CreatePrim("World/Cube", "Cube")
    with pytest.raises(ValueError):
        DeletePrims(())
    with pytest.raises(ValueError):
        SetTransform("/World/Cube")


@pytest.mark.parametrize("name", ["inputs:usePath\0:a", "inputs:script\0", "size\n"])
def test_an_attribute_name_cannot_hide_a_part_that_usd_ignores(name: str) -> None:
    # USD reads "inputs:usePath\0:a" as inputs:usePath, which is another name than the user approves.
    with pytest.raises(ValueError, match="control characters"):
        SetAttribute("/World/Node", name, True)


def test_secrets_are_not_in_repr() -> None:
    sentinel = "placeholder-not-a-real-key"
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:1234/v1", api_key=sentinel)
    server = McpServerConfig("s", "cmd", env=(("TOKEN", sentinel),))
    assert sentinel not in repr(config)
    assert sentinel not in repr(server)


def test_approval_is_never_requested_for_read_tools() -> None:
    with pytest.raises(ValueError):
        ApprovalRequest("c1", "find_prims", ToolEffect.READ, "", "{}")
