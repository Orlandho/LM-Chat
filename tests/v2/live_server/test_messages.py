# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Reading one JSON-RPC message: the exact limits. ``test_security`` sends the bad ones over a socket."""

from __future__ import annotations

import json
import random

import pytest

from orlandodorival.lm_chat.live_server.messages import (
    MAX_DEPTH,
    MAX_ID_CHARS,
    MAX_INTEGER_DIGITS,
    PARSE_ERROR,
    Request,
    RpcError,
    read_message,
)


def message(params: str, request_id: str = "1") -> bytes:
    return f'{{"jsonrpc":"2.0","id":{request_id},"method":"m","params":{{"x":{params}}}}}'.encode()


def fault(body: bytes) -> RpcError:
    with pytest.raises(RpcError) as info:
        read_message(body)
    return info.value


@pytest.mark.parametrize(("opening", "closing"), [("[", "]"), ('{"a":', "}")])
def test_nesting_has_an_exact_limit(opening: str, closing: str) -> None:
    inside = MAX_DEPTH - 2  # the message and its params are two levels
    assert isinstance(read_message(message(opening * inside + "1" + closing * inside)), Request)
    error = fault(message(opening * (inside + 1) + "1" + closing * (inside + 1)))
    assert (error.code, error.message) == (
        PARSE_ERROR,
        f"Parse error: over {MAX_DEPTH} levels of nesting, or unclosed ones.",
    )


def test_brackets_and_quotes_in_strings_are_no_nesting() -> None:
    """Random strings, against ``json`` itself."""
    pieces = ["[", "{", "]", "}", '"', "\\", "/", "\n", "u", "\x00", "\u00e9", "\U0001f600", ","]
    random_source = random.Random(81)  # noqa: S311 - the same texts in every run
    for _ in range(300):
        text = "".join(random_source.choices(pieces, k=random_source.randrange(80)))
        for ascii_only in (True, False):
            encoded = json.dumps({text: [text]}, ensure_ascii=ascii_only)
            read = read_message(message(encoded))
            assert read.params == {"x": {text: [text]}}


def test_whole_numbers_have_an_exact_limit() -> None:
    largest = "9" * MAX_INTEGER_DIGITS
    for sign in ("", "-"):
        assert read_message(message(sign + largest)).params == {"x": int(sign + largest)}
        assert fault(message(f"{sign}{largest}9")).message == "Parse error: a number is too large."


def test_ids_are_kept_as_they_came() -> None:
    longest = "x" * MAX_ID_CHARS
    for request_id in (0, -1, 2**53, "", "1", longest):
        read = read_message(message("1", json.dumps(request_id)))
        assert isinstance(read, Request)
        assert (read.id, type(read.id)) == (request_id, type(request_id))
