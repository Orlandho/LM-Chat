# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tool-call arguments as they go back to a provider in the history.

The stored ``ToolCall`` keeps what the model wrote, which can be broken: cut off by the
output limit, or not JSON at all. A server that parses the history refuses such a call
(LM Studio answers HTTP 500), and then every later request of the chat fails. So each
adapter sends the arguments through this module, and the error result of the call tells
the model what was wrong with them.
"""

from __future__ import annotations

import json
import math
from typing import cast

from ..domain.messages import ToolCall
from ..domain.values import JsonObject


def replay_arguments(call: ToolCall) -> JsonObject:
    """The arguments of ``call`` as an object that is valid JSON everywhere.

    An empty object when they are not a JSON object. ``NaN``, ``Infinity`` and numbers
    beyond the range of a float, which Python reads and other parsers refuse, become text.
    """
    return _parse(call)[0]


def replay_arguments_json(call: ToolCall) -> str:
    """``replay_arguments`` as JSON text: exactly what the model wrote whenever that is valid."""
    arguments, exact = _parse(call)
    return (call.arguments_json or "{}") if exact else json.dumps(arguments)


def _parse(call: ToolCall) -> tuple[JsonObject, bool]:
    """The arguments, and whether the model's own text can be sent as it is."""
    replaced: list[str] = []

    def as_text(literal: str) -> str:
        replaced.append(literal)
        return literal

    def number(literal: str) -> float | str:
        value = float(literal)
        return value if math.isfinite(value) else as_text(literal)

    try:
        value: object = json.loads(call.arguments_json or "{}", parse_constant=as_text, parse_float=number)
    except (ValueError, RecursionError):
        return {}, False
    if not isinstance(value, dict):
        return {}, False
    return cast("JsonObject", value), not replaced
