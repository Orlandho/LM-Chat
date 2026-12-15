# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Parsing rules of the server-sent events reader."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.providers._sse import SseEvent, SseProtocolError, iter_sse

from .fake_server import aiter_list


async def parse(*chunks: bytes) -> list[SseEvent]:
    return [event async for event in iter_sse(aiter_list(list(chunks)))]


async def test_basic_events_and_names() -> None:
    events = await parse(b"event: a\ndata: 1\n\ndata: 2\n\n")
    assert events == [SseEvent("a", "1"), SseEvent("", "2")]


async def test_multi_line_data_comments_and_unknown_fields() -> None:
    events = await parse(b": hello\nid: 7\nretry: 5\ndata: one\ndata:two\n\n")
    assert events == [SseEvent("", "one\ntwo")]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
async def test_line_terminators(newline: bytes) -> None:
    raw = b"data: x" + newline + newline + b"data: y" + newline + newline
    assert [e.data for e in await parse(raw)] == ["x", "y"]


async def test_split_at_every_byte() -> None:
    raw = "event: m\r\ndata: héllo\r\n\r\ndata: [DONE]\r\n\r\n".encode()
    events = await parse(*(raw[i : i + 1] for i in range(len(raw))))
    assert events == [SseEvent("m", "héllo"), SseEvent("", "[DONE]")]


async def test_crlf_split_between_chunks_is_one_terminator() -> None:
    events = await parse(b"data: a\r", b"\n\r", b"\ndata: b\n\n")
    assert [e.data for e in events] == ["a", "b"]


async def test_events_without_data_are_not_dispatched() -> None:
    assert await parse(b"event: ping\n\n") == []


async def test_last_event_without_blank_line_is_delivered() -> None:
    assert await parse(b"data: tail") == [SseEvent("", "tail")]


async def test_invalid_utf8_is_a_protocol_error() -> None:
    with pytest.raises(SseProtocolError):
        await parse(b"data: \xff\xfe\n\n")


async def test_truncated_utf8_at_end_is_a_protocol_error() -> None:
    with pytest.raises(SseProtocolError):
        await parse(b"data: \xc3")
