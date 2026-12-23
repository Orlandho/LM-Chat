# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Incremental parser for ``text/event-stream`` (server-sent events).

Follows the WHATWG parsing rules:
https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream
Lines end with CRLF, LF or CR; a leading byte order mark is skipped; ``:`` starts a
comment; ``data`` lines of one event are joined with a newline; a blank line dispatches
the event. Chunk boundaries may fall anywhere, including inside a UTF-8 sequence or
between the CR and LF of one line terminator. Owner: work piece (a).
"""

from __future__ import annotations

import codecs
from collections.abc import AsyncGenerator, AsyncIterable
from dataclasses import dataclass

# One event (or one unfinished line) longer than this many characters is treated as a
# protocol failure, not buffered forever.
MAX_EVENT_CHARS = 16 * 1024 * 1024


class SseProtocolError(Exception):
    """The byte stream is not valid server-sent events."""


@dataclass(frozen=True, slots=True)
class SseEvent:
    """One dispatched event. ``event`` is the empty string when no name was sent."""

    event: str
    data: str


class _Assembler:
    """Turns decoded text into events, one line at a time."""

    def __init__(self) -> None:
        self._event = ""
        self._data: list[str] = []
        self._size = 0

    def feed_line(self, line: str) -> SseEvent | None:
        """Consume one line (without terminator); return an event when one completes."""
        if not line:
            return self.flush()
        if line.startswith(":"):
            return None
        name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        self._size += len(line)
        if self._size > MAX_EVENT_CHARS:
            raise SseProtocolError("event exceeds the size limit")
        if name == "event":
            self._event = value
        elif name == "data":
            self._data.append(value)
        # "id", "retry" and unknown fields are irrelevant to chat streams.
        return None

    def flush(self) -> SseEvent | None:
        """Dispatch the pending event, if it has data."""
        event, data = self._event, self._data
        self._event, self._data, self._size = "", [], 0
        if not data:
            return None
        return SseEvent(event, "\n".join(data))


async def iter_sse(chunks: AsyncIterable[bytes]) -> AsyncGenerator[SseEvent, None]:
    """Parse ``chunks`` (raw response bytes) into events.

    Raises:
        SseProtocolError: invalid UTF-8, or an event longer than ``MAX_EVENT_CHARS``.
    """
    # "utf-8-sig" drops one leading U+FEFF, as the WHATWG algorithm requires.
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    assembler = _Assembler()
    pending = ""  # text after the last line terminator
    skip_lf = False  # the text so far ended with CR; an LF right after it belongs to it
    async for chunk in chunks:
        try:
            text = decoder.decode(chunk)
        except UnicodeDecodeError as exc:
            raise SseProtocolError("stream is not valid UTF-8") from exc
        if not text:
            continue  # e.g. a chunk holding only part of a UTF-8 sequence
        if skip_lf:
            skip_lf = False
            if text.startswith("\n"):
                text = text[1:]
        pending += text
        lines, pending, skip_lf = _split_lines(pending)
        if len(pending) > MAX_EVENT_CHARS:
            raise SseProtocolError("line exceeds the size limit")
        for line in lines:
            event = assembler.feed_line(line)
            if event is not None:
                yield event
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise SseProtocolError("stream ends inside a UTF-8 sequence") from exc
    if pending:
        event = assembler.feed_line(pending)
        if event is not None:
            yield event
    # Lenient on purpose: a server that closes without the final blank line still
    # delivers its last event.
    event = assembler.flush()
    if event is not None:
        yield event


def _split_lines(text: str) -> tuple[list[str], str, bool]:
    """Split ``text`` on CRLF, LF and CR.

    Returns the complete lines, the unfinished remainder, and whether the text ended
    with a CR (the next chunk may then start with the LF of a CRLF pair).
    """
    lines: list[str] = []
    start = 0
    i = 0
    n = len(text)
    ended_with_cr = False
    while i < n:
        ch = text[i]
        if ch == "\n":
            lines.append(text[start:i])
            start = i + 1
        elif ch == "\r":
            lines.append(text[start:i])
            if i + 1 < n:
                if text[i + 1] == "\n":
                    i += 1
            else:
                ended_with_cr = True
            start = i + 1
        i += 1
    return lines, text[start:], ended_with_cr
