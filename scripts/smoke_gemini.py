# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Live smoke of the native Gemini adapter: three streaming calls against the real API.

1. A user question with one tool offered: the model should call it (thought signature
   kept on the call).
2. The tool result goes back with the call and its signature: the model answers.
3. A follow-up with no tools, like the agent's final request.

The key comes from ``GEMINI_API_KEY``, else ``GOOGLE_API_KEY``, and is never printed.
Not part of CI (it needs a key and the network).

Usage, from the repository root::

    python scripts/smoke_gemini.py [model]    # default: gemini-3.5-flash-lite
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exts" / "orlandodorival.lm_chat"))

from orlandodorival.lm_chat.domain import (
    Done,
    Message,
    ProviderError,
    ReasoningDelta,
    StreamError,
    TextDelta,
    ToolCallDelta,
    ToolChoice,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from orlandodorival.lm_chat.providers import ChatProvider, ChatRequest
from orlandodorival.lm_chat.providers.presets import PRESETS, create_provider

DEFAULT_MODEL = "gemini-3.5-flash-lite"
WEATHER = ToolSpec(
    "get_weather",
    "Current temperature for a city, in Celsius.",
    '{"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},'
    ' "required": ["city"], "additionalProperties": false}',
    ToolEffect.READ,
)


def _show(label: str, done: Done) -> None:
    usage = done.usage
    tokens = f"in={usage.input_tokens} out={usage.output_tokens}" if usage else "no usage"
    print(f"[{label}] finish={done.finish_reason.value} {tokens}")
    if done.message.content:
        print(f"[{label}] text={done.message.content[:200]!r}")
    for call in done.message.tool_calls:
        signed = f"yes ({len(call.signature)} chars)" if call.signature else "no"
        print(f"[{label}] call {call.name}({call.arguments_json}) id={call.id} thoughtSignature={signed}")
    kept = sum(1 for r in done.message.reasoning if r.signature)
    print(f"[{label}] text-part signatures kept: {kept}")


async def _stream(provider: ChatProvider, request: ChatRequest, label: str) -> Done:
    counts = {"text": 0, "reasoning": 0, "tool_call": 0}
    async for event in provider.stream(request):
        if isinstance(event, TextDelta):
            counts["text"] += 1
        elif isinstance(event, ReasoningDelta):
            counts["reasoning"] += 1
        elif isinstance(event, ToolCallDelta):
            counts["tool_call"] += 1
        elif isinstance(event, StreamError):
            raise SystemExit(f"[{label}] {event.kind.value} (HTTP {event.status}): {event.message}")
        else:
            print(f"[{label}] deltas={counts}")
            _show(label, event)
            return event
    raise SystemExit(f"[{label}] the stream ended without a terminal event")


async def main(model: str) -> None:
    """Run the three calls."""
    key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key:
        raise SystemExit("set GEMINI_API_KEY (or GOOGLE_API_KEY)")
    provider = create_provider(replace(PRESETS["gemini"], api_key=key))
    print(f"provider={provider!r} model={model}")
    try:
        try:
            ids = [m.id for m in await provider.list_models()]
        except ProviderError as exc:
            raise SystemExit(f"[models] {exc.kind.value} (HTTP {exc.status}): {exc}") from None
        print(f"[models] {len(ids)} models can generateContent; {model} listed: {model in ids}")
        system = Message.system("You are a terse assistant. Use the tool for weather questions.")
        user = Message.user("What is the temperature in Paris right now?")
        first = await _stream(
            provider,
            ChatRequest(model, (system, user), tools=(WEATHER,), tool_choice=ToolChoice.auto()),
            "call 1",
        )
        if not first.message.tool_calls:
            raise SystemExit("the model did not call the tool")
        results = tuple(
            Message.tool(ToolResult(c.id, c.name, '{"celsius": 14.5}')) for c in first.message.tool_calls
        )
        history = (system, user, first.message, *results)
        second = await _stream(provider, ChatRequest(model, history, tools=(WEATHER,)), "call 2")
        follow_up = Message.user("Thanks. One word: warm or cold?")
        await _stream(provider, ChatRequest(model, (*history, second.message, follow_up)), "call 3")
    finally:
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL))
