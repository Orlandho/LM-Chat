# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The real provider adapters against the local fake server, for the LMCHAT-20 tests.

``Adapter`` builds one adapter (OpenAI-compatible or Anthropic) and the SSE bytes its
API would stream for a text answer or a tool call. ``Replay`` lets one test script a
different streamed answer for each request of a turn.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from orlandodorival.lm_chat.domain import StreamEvent
from orlandodorival.lm_chat.providers import (
    ChatProvider,
    ChatRequest,
    ModelInfo,
    ProviderConfig,
    ProviderKind,
)
from orlandodorival.lm_chat.providers.anthropic import AnthropicProvider
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider

from ..providers.fake_server import FakeServer, Script, sse

Stream = list[bytes]


def _openai_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    return sse({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def openai_text(text: str) -> Stream:
    return [_openai_chunk({"role": "assistant", "content": text}), _openai_chunk({}, "stop"), sse("[DONE]")]


def openai_call(call_id: str, name: str, arguments_json: str) -> Stream:
    call = {
        "index": 0,
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments_json},
    }
    return [_openai_chunk({"tool_calls": [call]}), _openai_chunk({}, "tool_calls"), sse("[DONE]")]


def _anthropic_event(payload: dict[str, Any]) -> bytes:
    return sse(payload, event=str(payload["type"]))


def _anthropic_message(block: dict[str, Any], delta: dict[str, Any], stop_reason: str) -> Stream:
    start: dict[str, Any] = {"id": "msg_1", "content": [], "usage": {"input_tokens": 10, "output_tokens": 1}}
    return [
        _anthropic_event({"type": "message_start", "message": start}),
        _anthropic_event({"type": "content_block_start", "index": 0, "content_block": block}),
        _anthropic_event({"type": "content_block_delta", "index": 0, "delta": delta}),
        _anthropic_event({"type": "content_block_stop", "index": 0}),
        _anthropic_event(
            {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 5}}
        ),
        _anthropic_event({"type": "message_stop"}),
    ]


def anthropic_text(text: str) -> Stream:
    return _anthropic_message({"type": "text", "text": ""}, {"type": "text_delta", "text": text}, "end_turn")


def anthropic_call(call_id: str, name: str, arguments_json: str) -> Stream:
    block: dict[str, Any] = {"type": "tool_use", "id": call_id, "name": name, "input": {}}
    return _anthropic_message(block, {"type": "input_json_delta", "partial_json": arguments_json}, "tool_use")


@dataclass(frozen=True)
class Adapter:
    """One provider adapter: how to build it and what its API streams."""

    name: str
    kind: ProviderKind
    path: str
    factory: Callable[[ProviderConfig], ChatProvider]
    text: Callable[[str], Stream]
    call: Callable[[str, str, str], Stream]

    def make(self, server: FakeServer) -> ChatProvider:
        # A local fake server; the key is a placeholder, not a credential.
        return self.factory(ProviderConfig(self.kind, server.base_url, api_key="test-key"))


OPENAI = Adapter(
    "openai_compat",
    ProviderKind.OPENAI_COMPAT,
    "/v1/chat/completions",
    OpenAICompatProvider,
    openai_text,
    openai_call,
)
ANTHROPIC = Adapter(
    "anthropic", ProviderKind.ANTHROPIC, "/v1/messages", AnthropicProvider, anthropic_text, anthropic_call
)
ADAPTERS = (OPENAI, ANTHROPIC)


class Replay(ChatProvider):
    """A real adapter whose server streams ``streams[n]`` for the n-th request."""

    def __init__(self, adapter: Adapter, server: FakeServer, streams: Sequence[Stream]) -> None:
        self._inner = adapter.make(server)
        self._server = server
        self._path = adapter.path
        self._streams = list(streams)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self._server.script("POST", self._path, Script(chunks=self._streams.pop(0)))
        return self._inner.stream(request)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        return await self._inner.list_models()

    async def aclose(self) -> None:
        await self._inner.aclose()


def bodies(server: FakeServer) -> list[dict[str, Any]]:
    """The JSON bodies the server received, in order."""
    return [request.body for request in server.requests if request.body is not None]
