# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Recognize a tool call that a model wrote as plain text instead of requesting it.

Local models do this when the server does not parse their call syntax, typically in the
last request of a turn, which offers no tools. The check is narrow on purpose: the whole
text must be complete calls in a known syntax (Gemma's, or the ``<tool_call>`` tags of
Hermes and Qwen), each to a tool of this session. Text before, between or after the calls,
as in an answer that explains or quotes one, means no match.
"""

from __future__ import annotations

import re
from collections.abc import Container

_CALL = re.compile(
    r"""\s*(?:
        <\|tool_call>\s*call:(?P<gemma>[\w.-]+)\s*\{.*?\}\s*<tool_call\|>
      | <tool_call>\s*\{\s*"name"\s*:\s*"(?P<json>[\w.-]+)".*?\}\s*</tool_call>
      | <tool_call>\s*<function=(?P<xml>[\w.-]+)>.*?</function>\s*</tool_call>
    )\s*""",
    re.VERBOSE | re.DOTALL,
)


def is_only_raw_calls(text: str, tool_names: Container[str]) -> bool:
    """True when ``text`` is nothing but tool calls written as text, all to ``tool_names``."""
    position = 0
    while position < len(text):
        match = _CALL.match(text, position)
        if match is None or (match["gemma"] or match["json"] or match["xml"]) not in tool_names:
            return False
        position = match.end()
    return position > 0
