# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the model is told about calls with broken arguments, or in an answer that was cut.

The provider adapters send broken arguments back as an empty object, because servers
refuse a history that they cannot parse (``providers/_replay.py``). The error result is
then the only place where the model can see what it wrote, so it quotes the part that
matters. The exception is an answer that a content filter stopped: a quote could make the
filter stop the next request too.
"""

from __future__ import annotations

import json
import re
import sys

from ..domain.errors import ToolArgumentError
from ..domain.messages import ToolCall
from ..tools._text import quote_line
from .events import CutBy

CUT_OFF_TEXT = (
    "Error: the call was not executed: its arguments were cut off by the output token limit. "
    "Send a shorter call, or split the work into several calls."
)
# For the complete calls of an answer that the limit ended.
NOT_RUN_TEXT = (
    "Error: the call was not executed: the output token limit ended this answer before it was "
    "finished. Send this call again, with fewer calls per answer."
)
# Both texts, by what cut the answer. The advice for a filter is not to try the same again.
CUT_OFF_TEXTS = {
    CutBy.OUTPUT_LIMIT: CUT_OFF_TEXT,
    CutBy.CONTEXT_WINDOW: (
        "Error: the call was not executed: its arguments were cut off by the end of the model's context "
        "window. Send a shorter call, or split the work into several calls."
    ),
    CutBy.CONTENT_FILTER: (
        "Error: the call was not executed: its arguments were cut off by a content filter of the "
        "provider. Do not send the same call again: go on without it, or tell the user that the filter "
        "stopped it."
    ),
}
NOT_RUN_TEXTS = {
    CutBy.OUTPUT_LIMIT: NOT_RUN_TEXT,
    CutBy.CONTEXT_WINDOW: (
        "Error: the call was not executed: the end of the model's context window ended this answer "
        "before it was finished. Send this call again, with fewer calls per answer."
    ),
    CutBy.CONTENT_FILTER: (
        "Error: the call was not executed: a content filter of the provider ended this answer before it "
        "was finished. Do not send the same answer again: go on without what the filter stopped, or "
        "tell the user about it."
    ),
}
_LIMITS = {
    CutBy.OUTPUT_LIMIT: "the output token limit",
    CutBy.CONTEXT_WINDOW: "the end of the model's context window",
}

_EXCERPT = 80  # characters of the arguments that are quoted
_ESCAPE_MAX = 10  # the longest escape of one character, so that quote_line never cuts
_EMPTY_NOTE = "This history shows the call with empty arguments."
# The only characters that NFKC folds to "<": escaped, so the quote cannot imitate a tag.
_LESS_THAN_ESCAPES = str.maketrans(
    {char: f"\\u{ord(char):04x}" for char in "<\N{SMALL LESS-THAN SIGN}\N{FULLWIDTH LESS-THAN SIGN}"}
)
_LITERALS = ("true", "false", "null", "NaN", "Infinity", "-Infinity")  # what json.loads reads
_CUT_NUMBER = re.compile(r"\.|[eE][+-]?")  # what is left of "1." or "2e" after its valid start
_CUT_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{0,4}")  # json.loads refuses four digits at the very end too
_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{}]', re.DOTALL)


def cut_answer_text(call: ToolCall, cut_by: CutBy, *, last: bool) -> str:
    """For each call of an answer that ``cut_by`` ended: none of them runs.

    Only the ``last`` call can be cut off. Its arguments can also be missing (the adapters
    then write ``{}``) or be complete, with the answer ended just after them.
    """
    if last and call.arguments_json.strip() in ("", "{}"):
        return CUT_OFF_TEXTS[cut_by]
    try:
        call.parse_arguments()
    except ToolArgumentError as error:
        cut_off = last and _stops_early(call.arguments_json, error.__cause__)
        if cut_by is CutBy.CONTENT_FILTER:
            return (CUT_OFF_TEXTS if cut_off else NOT_RUN_TEXTS)[cut_by]
        if cut_off:
            return f"{CUT_OFF_TEXTS[cut_by]} What you sent ended with {_ending(call)}. {_EMPTY_NOTE}"
        return not_an_object_text(call, error, _LIMITS[cut_by])
    return NOT_RUN_TEXTS[cut_by]


def not_an_object_text(
    call: ToolCall, error: ToolArgumentError, limit: str = _LIMITS[CutBy.OUTPUT_LIMIT]
) -> str:
    """For any other call that ``ToolCall.parse_arguments`` refused with ``error``.

    Some servers report a normal end for an answer that the limit cut off, so arguments
    that stop before their JSON ends are said to be possibly cut off, by ``limit``.
    """
    sent, cause = call.arguments_json, error.__cause__
    if _stops_early(sent, cause):
        return (
            f"Error: {error}. The arguments stop before the JSON ends, so they may have been cut off by "
            f"{limit}. Send a shorter call, with the arguments as one JSON object. "
            f"What you sent ended with {_ending(call)}. {_EMPTY_NOTE}"
        )
    start = max(0, _fault_position(sent, cause) - _EXCERPT // 2)
    return (
        f"Error: {error}. Send the arguments as one JSON object. "
        f"What you sent has, at the error, {_quote(sent[start : start + _EXCERPT])}. {_EMPTY_NOTE}"
    )


def _stops_early(sent: str, cause: BaseException | None) -> bool:
    """Whether more text could have made ``sent`` valid: its JSON is right as far as it goes."""
    if not isinstance(cause, json.JSONDecodeError):
        return False
    if cause.msg.startswith("Unterminated string"):
        return True
    rest = sent[cause.pos :]
    if cause.msg.startswith("Invalid \\u"):  # the position is inside the escape
        return _CUT_ESCAPE.fullmatch(sent, max(0, sent.rfind("\\"))) is not None
    return (
        not rest.strip()
        or any(literal.startswith(rest) for literal in _LITERALS)
        or (sent[cause.pos - 1 : cause.pos].isdigit() and _CUT_NUMBER.fullmatch(rest) is not None)
    )


def _fault_position(sent: str, cause: BaseException | None) -> int:
    """Where the fault is. Python gives no position for long integers and deep nesting."""
    if isinstance(cause, json.JSONDecodeError):
        return cause.pos
    if "digits" in str(cause):
        number = re.search(rf"[0-9]{{{sys.get_int_max_str_digits() + 1}}}", sent)
        return number.start() if number else 0
    if "nested" in str(cause):
        return _deepest(sent)
    return 0


def _deepest(sent: str) -> int:
    """Where the deepest object or list opens."""
    depth = deepest = position = 0
    for token in _TOKENS.finditer(sent):
        if token[0] in "[{":
            depth += 1
            if depth > deepest:
                deepest, position = depth, token.start()
        elif token[0] in "]}":
            depth -= 1
    return position


def _ending(call: ToolCall) -> str:
    return _quote(call.arguments_json[-_EXCERPT:])


def _quote(text: str) -> str:
    return quote_line(text, _EXCERPT * _ESCAPE_MAX).translate(_LESS_THAN_ESCAPES)
