# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Value aliases and JSON helpers.

JSON-valued fields of domain types are stored as JSON text (``str``), so every
domain value is deeply immutable and hashable. Parse them on use.
"""

from __future__ import annotations

import json
from typing import TypeAlias, cast

JsonValue: TypeAlias = "bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None"
JsonObject: TypeAlias = "dict[str, JsonValue]"
Vec3: TypeAlias = tuple[float, float, float]


def parse_json_object(text: str) -> JsonObject:
    """Parse ``text`` as a JSON object.

    Raises:
        ValueError: ``text`` is not valid JSON, is nested too deeply or is not a JSON object.
    """
    try:
        value = json.loads(text)
    except RecursionError:  # json.loads raises it for a few thousand nested levels
        raise ValueError("the JSON is nested too deeply") from None
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return cast("JsonObject", value)
