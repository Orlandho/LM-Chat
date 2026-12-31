# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A model that takes its time: when to say that nothing has come yet (LMCHAT-167). Kit-free.

A server on the user's computer loads a large model with the first message, which can take a minute or two.
The request waits for it, as it should, and a chat that says nothing meanwhile looks broken.

It is the provider that is watched, and not the events of the turn: a long call of a tool is an answer that
comes, although the turn has no event for it, and a question to the user is no wait for the model.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable

from ..domain.events import StreamEvent
from ..providers.base import ChatProvider, ChatRequest, ModelInfo

__all__ = ["SLOW_ANSWER_S", "SlowAnswers"]

SLOW_ANSWER_S = 20.0
"""A model that is loaded starts to answer sooner, as a rule."""


class SlowAnswers:
    """Tells its host when a request to the model has got nothing for ``wait_s``, and when something came."""

    def __init__(self, *, wait_s: float = SLOW_ANSWER_S) -> None:
        self.wait_s = wait_s
        self.on_slow: Callable[[bool], None] | None = None
        """True: nothing yet. False: the answer came after all. The host sets it, and takes it away."""

    def tell(self, is_slow: bool) -> None:
        """Pass it on, if somebody listens."""
        if self.on_slow is not None:
            self.on_slow(is_slow)

    def watch(self, provider: ChatProvider) -> ChatProvider:
        """``provider``, with its requests watched."""
        return _WatchedProvider(provider, self)


class _WatchedProvider(ChatProvider):
    """Passes everything on."""

    def __init__(self, provider: ChatProvider, answers: SlowAnswers) -> None:
        self._provider = provider
        self._answers = answers

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        return self._watch(self._provider.stream(request))

    async def _watch(self, events: AsyncIterator[StreamEvent]) -> AsyncGenerator[StreamEvent, None]:
        told = False

        async def wait() -> None:
            nonlocal told
            await asyncio.sleep(self._answers.wait_s)
            told = True
            self._answers.tell(True)

        waiting = asyncio.ensure_future(wait())
        try:
            async for event in events:
                waiting.cancel()
                if told:
                    told = False
                    self._answers.tell(False)
                yield event
        finally:
            waiting.cancel()
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        return await self._provider.list_models()

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``."""
        return await self._provider.context_window(model)

    def assumed_window(self) -> int:
        """See ``ChatProvider.assumed_window``."""
        return self._provider.assumed_window()

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._provider.aclose()
