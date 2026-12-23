# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tool description shared by providers (which advertise it) and tools (which run it)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from .values import JsonObject, parse_json_object

# Accepted by both the OpenAI and Anthropic tool APIs.
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ToolEffect(StrEnum):
    """What a tool can change. Drives approval and trust.

    READ: reads the stage or app state. Never asks for approval.
    WRITE: changes the open stage through ``SceneGateway.apply``. Asks for approval;
        undoable as one step.
    EXTERNAL: may act beyond the stage (``run_python``, MCP, files, network). Asks
        for approval on every call; its output is untrusted data.
    """

    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Name, description and JSON Schema of a tool, as shown to the model.

    ``parameters_json`` is a JSON Schema object serialized as JSON text. ``on_stage`` marks an
    EXTERNAL tool that also acts on the open stage, as every WRITE tool does; it is for the
    agent loop, and no provider sends it.
    """

    name: str
    description: str
    parameters_json: str
    effect: ToolEffect
    on_stage: bool = False

    def __post_init__(self) -> None:
        if not _TOOL_NAME.match(self.name):
            raise ValueError(f"invalid tool name: {self.name!r}")
        schema = parse_json_object(self.parameters_json)
        if schema.get("type") != "object":
            raise ValueError("tool parameters schema must have type 'object'")

    def parameters(self) -> JsonObject:
        """Return the parameters schema as a new dict."""
        return parse_json_object(self.parameters_json)


class ToolChoiceMode(StrEnum):
    """How the model may use the offered tools in one request.

    AUTO: it decides. NONE: it must not call tools. REQUIRED: it must call at least
    one tool. TOOL: it must call the tool named in ``ToolChoice.tool_name``.
    """

    AUTO = "auto"
    NONE = "none"
    REQUIRED = "required"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolChoice:
    """Tool-use constraint for one request. ``tool_name`` is set for TOOL mode only."""

    mode: ToolChoiceMode = ToolChoiceMode.AUTO
    tool_name: str | None = None

    def __post_init__(self) -> None:
        if self.mode == ToolChoiceMode.TOOL:
            if not self.tool_name or not _TOOL_NAME.match(self.tool_name):
                raise ValueError(f"TOOL mode needs a valid tool name, got {self.tool_name!r}")
        elif self.tool_name is not None:
            raise ValueError("tool_name is only allowed in TOOL mode")

    @classmethod
    def auto(cls) -> ToolChoice:
        """The model decides whether to call tools."""
        return cls(ToolChoiceMode.AUTO)

    @classmethod
    def none(cls) -> ToolChoice:
        """The model must not call tools."""
        return cls(ToolChoiceMode.NONE)

    @classmethod
    def required(cls) -> ToolChoice:
        """The model must call at least one tool."""
        return cls(ToolChoiceMode.REQUIRED)

    @classmethod
    def tool(cls, name: str) -> ToolChoice:
        """The model must call the tool ``name``."""
        return cls(ToolChoiceMode.TOOL, name)
