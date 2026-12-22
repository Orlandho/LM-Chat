# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the model is told about a call whose arguments are not a JSON object.

The provider adapters send such a call back with empty arguments, because servers refuse
a history that they cannot parse (``providers/_replay.py``). The error result is then the
only place where the model can see what it wrote, so it quotes the part that matters.
"""

from __future__ import annotations

import json

from ..domain.errors import ToolArgumentError
from ..domain.messages import ToolCall
from ..tools._text import quote_line

_EXCERPT = 80  # characters of the arguments that are quoted
_ESCAPE_MAX = 10  # the longest escape of one character, so that quote_line never cuts
_EMPTY_NOTE = "This history shows the call with empty arguments."
# The only characters that NFKC folds to "<": escaped, so the quote cannot imitate a tag.
_LESS_THAN_ESCAPES = str.maketrans(
    {char: f"\\u{ord(char):04x}" for char in "<\N{SMALL LESS-THAN SIGN}\N{FULLWIDTH LESS-THAN SIGN}"}
)


def cut_off_text(call: ToolCall) -> str:
    """For a call that the provider says was cut off by the output limit."""
    text = (
        "Error: the call was not executed: its arguments were cut off by the output token limit. "
        "Send a shorter call, or split the work into several calls."
    )
    if not has_arguments(call):
        return text
    return f"{text} What you sent ended with {_quote(call.arguments_json[-_EXCERPT:])}. {_EMPTY_NOTE}"


def not_an_object_text(call: ToolCall, error: ToolArgumentError) -> str:
    """For any other call that ``ToolCall.parse_arguments`` refused with ``error``.

    Some servers report a normal end for an answer that the limit cut off, so arguments
    that stop before their JSON ends are said to be possibly cut off.
    """
    sent, cause = call.arguments_json, error.__cause__
    position = cause.pos if isinstance(cause, json.JSONDecodeError) else 0
    if isinstance(cause, json.JSONDecodeError) and (
        cause.msg.startswith("Unterminated string") or position >= len(sent.rstrip())
    ):
        return (
            f"Error: {error}. The arguments stop before the JSON ends, so they may have been cut off by "
            "the output token limit. Send a shorter call, with the arguments as one JSON object. "
            f"What you sent ended with {_quote(sent[-_EXCERPT:])}. {_EMPTY_NOTE}"
        )
    start = max(0, position - _EXCERPT // 2)
    return (
        f"Error: {error}. Send the arguments as one JSON object. "
        f"What you sent has, at the error, {_quote(sent[start : start + _EXCERPT])}. {_EMPTY_NOTE}"
    )


def has_arguments(call: ToolCall) -> bool:
    """False when nothing of the arguments arrived (the adapters then write ``{}``)."""
    return call.arguments_json.strip() not in ("", "{}")


def _quote(text: str) -> str:
    return quote_line(text, _EXCERPT * _ESCAPE_MAX).translate(_LESS_THAN_ESCAPES)
