# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What both MCP servers say about a tool and its result, as plain JSON.

``mcp_server/`` serves a USD file with the official SDK, and ``live_server/`` serves the stage that is
open in Omniverse without it, because Kit has no SDK. A client must see the same tools and the same
form of results from both, so both are made here. This module knows nothing of the SDK or of HTTP.
"""

from __future__ import annotations

import json

from ..domain.tools import ToolEffect
from ..domain.values import JsonObject
from .recording import output_schema

# Claude Code moves a result over 50,000 characters to a file (code.claude.com/docs/en/mcp).
MAX_TEXT_CHARS = 40_000
MAX_STRUCTURED_CHARS = 40_000


def tool_entry(name: str, description: str, schema: JsonObject, effect: ToolEffect) -> JsonObject:
    """One tool of ``tools/list``: a READ tool is read-only, and any other one may be destructive."""
    annotations: JsonObject = {"readOnlyHint": True, "openWorldHint": False}
    if effect is not ToolEffect.READ:
        # Both hints only mean something for a tool that is not read-only.
        annotations |= {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False}
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "outputSchema": output_schema(name),
        "annotations": annotations,
    }


def tool_result(
    text: str, data: JsonObject | None, notice: str, *, limit: int = MAX_STRUCTURED_CHARS
) -> JsonObject:
    """A successful result: ``text``, and ``{"notice", "data"}`` as structured content.

    ``data`` over ``limit`` characters is left out, and the notice says so.
    """
    if data is not None and len(json.dumps(data)) > limit:
        data = None
        notice = f"{notice} The result is too large to repeat here; see the text.".strip()
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": {"notice": notice, "data": data},
    }


def error_result(text: str) -> JsonObject:
    """A failed call, as a result, so that the model can react to it."""
    return {"content": [{"type": "text", "text": text}], "isError": True}


def cut(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    """``text``, with at most ``limit`` characters of it and a note of how many are missing."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} more characters truncated]"
