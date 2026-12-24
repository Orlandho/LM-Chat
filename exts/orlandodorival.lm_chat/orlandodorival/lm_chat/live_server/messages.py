# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""JSON-RPC 2.0 messages: from the bytes of a request to a checked message, and back to bytes.

The bytes come from another program, so nothing of them is trusted:

- The nesting is measured before ``json.loads`` sees the text. ``json.loads`` stops at Python's
  recursion limit, which another extension of the Omniverse process can raise until the C stack
  overflows, and that would end Omniverse.
- NaN, infinity and numbers beyond a double (``1e999``) are refused, and so are whole numbers of more
  than ``MAX_INTEGER_DIGITS`` digits. No tool needs them, and each one breaks something later on.
- Text must be Unicode. JSON can hold half of a surrogate pair as an escape, which has no UTF-8 form:
  Omniverse could not show it to the user in the approval prompt.
- A repeated name in an object is refused: two readers could see two different calls.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, cast

from ..domain.values import JsonObject, JsonValue
from ..tools._text import replace_lone_surrogates

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022
# For a purpose that MCP does not define, a code outside the range that JSON-RPC reserves.
REQUEST_CANCELLED = -32800

MAX_DEPTH = 32
MAX_INTEGER_DIGITS = 19  # a signed 64-bit integer has 19 at most
MAX_ID_CHARS = 256

RequestId: TypeAlias = "str | int"

_ONE_KIND_OF_BRACKET = bytes.maketrans(b"{}", b"[]")
_NOT_A_BRACKET = bytes(set(range(256)) - set(b"[]{}"))
_SURROGATE_ESCAPE = re.compile(rb"\\u[dD][89a-fA-F]")


class RpcError(Exception):
    """A request that gets a JSON-RPC error. ``message`` quotes nothing that could hold a secret."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        request_id: RequestId | None = None,
        data: JsonObject | None = None,
        status: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.request_id = request_id
        self.data = data
        self.status = status


@dataclass(frozen=True, slots=True)
class Request:
    """A message that waits for an answer."""

    id: RequestId
    method: str
    params: JsonObject


@dataclass(frozen=True, slots=True)
class Notification:
    """A message without an answer."""

    method: str
    params: JsonObject


def read_message(body: bytes) -> Request | Notification:
    """Read one JSON-RPC request or notification. Raises RpcError, with the id if it could be read."""
    value = _parse(body)
    if isinstance(value, list):
        raise RpcError(INVALID_REQUEST, "Batches are not supported: send one message in each request.")
    if not isinstance(value, dict):
        raise RpcError(INVALID_REQUEST, "The message must be a JSON object.")
    request_id = _request_id(value)
    if _SURROGATE_ESCAPE.search(body) and _has_lone_surrogate(value):
        fault = "The message holds half of a surrogate pair, which is not text."
        if _has_lone_surrogate(request_id):
            request_id = None
        raise RpcError(INVALID_REQUEST, fault, request_id=request_id)
    if value.get("jsonrpc") != "2.0":
        raise RpcError(INVALID_REQUEST, 'The message must have "jsonrpc": "2.0".', request_id=request_id)
    method = value.get("method")
    if not isinstance(method, str):
        raise RpcError(INVALID_REQUEST, "The method must be a string.", request_id=request_id)
    params = value.get("params", {})
    if not isinstance(params, dict):
        raise RpcError(INVALID_REQUEST, "The params must be a JSON object.", request_id=request_id)
    if request_id is None:
        return Notification(method, params)
    return Request(request_id, method, params)


def _parse(body: bytes) -> JsonValue:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise RpcError(PARSE_ERROR, "Parse error: the message is not UTF-8.") from None
    if _is_deeper_than(body, MAX_DEPTH):
        raise RpcError(PARSE_ERROR, f"Parse error: over {MAX_DEPTH} levels of nesting, or unclosed ones.")
    try:
        return cast(
            "JsonValue",
            json.loads(
                text,
                parse_constant=_refuse_constant,
                parse_float=_finite,
                parse_int=_integer,
                object_pairs_hook=_object,
            ),
        )
    except json.JSONDecodeError:
        raise RpcError(PARSE_ERROR, "Parse error: the message is not valid JSON.") from None
    except (ValueError, RecursionError) as error:
        raise RpcError(PARSE_ERROR, f"Parse error: {error}.") from None


def _is_deeper_than(body: bytes, limit: int) -> bool:
    r"""Whether arrays and objects are nested deeper than ``limit``, or are not closed.

    In a few passes over the bytes, each one in C, so a large message takes no time that Omniverse would
    notice. First the escapes ``\\`` and ``\"`` go, so that every quote left starts or ends a string,
    and the strings go with their quotes. What is left loses one level of brackets, the innermost
    one, in each pass. A backslash outside a string can mislead this, but ``json.loads`` stops there.
    """
    outside = b"".join(body.replace(b"\\\\", b"").replace(b'\\"', b"").split(b'"')[::2])
    brackets = outside.translate(_ONE_KIND_OF_BRACKET, _NOT_A_BRACKET)
    for _ in range(limit):
        if not brackets:
            return False
        brackets = brackets.replace(b"[]", b"")
    return bool(brackets)


def _refuse_constant(_literal: str) -> NoReturn:
    raise ValueError("NaN and infinity are not JSON")


def _finite(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError("a number is too large")
    return value


def _integer(literal: str) -> int:
    if len(literal.lstrip("-")) > MAX_INTEGER_DIGITS:
        raise ValueError("a number is too large")
    return int(literal)


def _object(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("an object repeats a name")
    return value


def _has_lone_surrogate(value: JsonValue) -> bool:
    try:
        json.dumps(value, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        return True
    return False


def _request_id(message: JsonObject) -> RequestId | None:
    """The id of a request, or None for a notification."""
    if "id" not in message:
        return None
    value = message["id"]
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise RpcError(INVALID_REQUEST, "The id must be a string or a whole number.")
    if isinstance(value, str) and len(value) > MAX_ID_CHARS:
        raise RpcError(INVALID_REQUEST, f"The id is longer than {MAX_ID_CHARS} characters.")
    return value


# ------------------------------------------------------------------------------- answers


def result_message(request_id: RequestId, result: Mapping[str, JsonValue]) -> bytes:
    """A successful answer."""
    return _encode({"jsonrpc": "2.0", "id": request_id, "result": dict(result)})


def error_message(error: RpcError) -> bytes:
    """The answer to a request that failed. Its id is null if it could not be read."""
    detail: JsonObject = {"code": error.code, "message": error.message}
    if error.data is not None:
        detail["data"] = error.data
    return _encode({"jsonrpc": "2.0", "id": error.request_id, "error": detail})


def _encode(message: JsonObject) -> bytes:
    text = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return replace_lone_surrogates(text).encode()  # the text of a stage can hold one
