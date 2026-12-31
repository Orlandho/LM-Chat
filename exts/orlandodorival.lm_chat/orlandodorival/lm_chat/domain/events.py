# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Provider stream events.

A provider stream yields any number of TextDelta, ReasoningDelta and ToolCallDelta
events, then exactly one terminal event (Done or StreamError), then stops.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from .errors import ProviderErrorCause, ProviderErrorKind
from .messages import Message


class FinishReason(StrEnum):
    """Why the model stopped generating.

    LENGTH is the output token limit and CONTEXT_WINDOW the end of the model's context
    window. REFUSAL is a content filter of the provider that stopped an answer; a request that
    was declined as a whole ends with a ``StreamError`` of kind REFUSAL instead.
    """

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTEXT_WINDOW = "context_window"
    REFUSAL = "refusal"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts reported by the provider, when available.

    ``input_tokens`` is the whole prompt and ``output_tokens`` includes any thinking. The
    cache counts are the parts of ``input_tokens`` read from and written to a prompt
    cache; 0 also when the adapter does not report them. ``inference_geo`` is the region
    that ran the request, which can change its price; None when not reported.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    inference_geo: str | None = None


@dataclass(frozen=True, slots=True)
class TextDelta:
    """A fragment of assistant text."""

    text: str


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    """A fragment of model reasoning.

    ``index`` orders reasoning blocks within one response. ``signature`` is set on the
    delta that carries the block's signature (its ``text`` may then be empty).
    """

    text: str
    index: int = 0
    signature: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCallDelta:
    """A fragment of a tool call, for progress display only.

    ``id`` and ``name`` arrive on the first fragment of each ``index``. The complete
    calls are in ``Done.message.tool_calls``.
    """

    index: int
    id: str | None = None
    name: str | None = None
    arguments_fragment: str = ""


@dataclass(frozen=True, slots=True)
class Done:
    """Terminal event of a successful stream.

    ``message`` is the complete assistant message: all text, all tool calls in order
    and all reasoning blocks with their signatures. It is the only source the agent
    uses to update the conversation. ``model`` is the one that answered, if the server is known to say it as
    it is (LM Studio), else "".
    """

    message: Message
    finish_reason: FinishReason
    usage: Usage | None = None
    model: str = ""


@dataclass(frozen=True, slots=True)
class StreamError:
    """Terminal event of a failed stream. ``message`` never contains secrets.

    ``usage`` is set when the server finished the response and reported its tokens, but the
    response is no answer (a refusal, for example).
    ``retry_after_s`` is the wait that the server asked for before another request. ``cause`` says more than
    ``kind``, if anything is known.
    """

    kind: ProviderErrorKind
    message: str
    status: int | None = None
    retryable: bool = False
    usage: Usage | None = None
    retry_after_s: float | None = None
    cause: ProviderErrorCause | None = None


StreamEvent: TypeAlias = TextDelta | ReasoningDelta | ToolCallDelta | Done | StreamError
TerminalEvent: TypeAlias = Done | StreamError
