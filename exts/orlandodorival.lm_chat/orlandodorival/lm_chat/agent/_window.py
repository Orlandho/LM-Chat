# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An answer that fills the model's context window, and the requests after it (LMCHAT-110).

A conversation that fits, but leaves little room for the answer, gives no error. LM Studio stops
the answer where the context ends and says ``finish_reason: "length"``, the same as for an output
limit. Every later message then got a cut answer too, with a notice about the wrong limit.

``WindowWatch`` does two things about it:

- When such an answer ends, it asks the provider for the context that the model has now. If the
  tokens of the request and the answer reach it, the window ended the answer.
- It remembers the conversation that filled the window. A request that goes on with the same
  conversation cannot fit any better, so it goes in the next shorter form (``_conversation``)
  from the start, also in later turns. Another chat is not affected. Nor is this one once the
  model has a larger window: the user can load it again with more context.

An answer that ends by length stays one of an output limit when the provider does not know the
window or reports no usage.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..domain.errors import ProviderErrorKind
from ..domain.events import Done, FinishReason, StreamError, Usage
from ..domain.messages import Message
from ..providers.base import ChatProvider
from ._conversation import Effects, Fit, shorter

NO_ROOM_TEXT = "the model's context window was full before any answer; thinking counts too"
# Servers do not count alike: an example in LM Studio's documentation reports 9 tokens for a limit of 10.
# https://github.com/lmstudio-ai/docs/blob/main/1_developer/2_rest/endpoints.mdx
_COUNT_SLACK = 8


@dataclass(frozen=True, slots=True)
class _Full:
    """A conversation that filled the window: its messages, the step they went at, and the window."""

    messages: tuple[Message, ...]
    step: int
    window: int | None  # None when the provider does not tell


class WindowWatch:
    """What one loop knows about the context window of its model."""

    def __init__(self, provider: ChatProvider, model: str) -> None:
        self._provider = provider
        self._model = model
        self._full: _Full | None = None

    async def end_of(
        self, messages: tuple[Message, ...], fit: Fit, end: Done | StreamError
    ) -> Done | StreamError:
        """``end``, which ended the answer to ``messages`` sent as ``fit`` says, with the right cause.

        If it blames the output limit and it was the window, it names the window instead.
        """
        window: int | None = None
        if isinstance(end, Done):
            if end.finish_reason is FinishReason.LENGTH:
                window = await self._reached(end.usage)
                if window is not None:
                    end = replace(end, finish_reason=FinishReason.CONTEXT_WINDOW)
            is_full = end.finish_reason is FinishReason.CONTEXT_WINDOW
        else:
            if end.kind is ProviderErrorKind.OUTPUT_LIMIT:
                window = await self._reached(end.usage)
            is_full = window is not None
            if is_full:
                end = replace(end, kind=ProviderErrorKind.CONTEXT_LENGTH, message=NO_ROOM_TEXT)
        if is_full:
            self._full = _Full(messages, fit.step, window)
        return end

    async def _reached(self, usage: Usage | None) -> int | None:
        """The window of the model if ``usage`` reaches it; None if it does not, or nobody says."""
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return None
        window = await self._provider.context_window(self._model)
        used = usage.input_tokens + usage.output_tokens
        return window if window is not None and used + _COUNT_SLACK >= window else None

    async def next_fit(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit, effects: Effects
    ) -> Fit:
        """``fit``, or a shorter one if these messages go on with those that filled the window."""
        full = self._full
        if full is None or fit.step > full.step or not _starts_with((*history, *turn), full.messages):
            return fit
        if full.window is not None:
            window = await self._provider.context_window(self._model)
            if window is not None and window > full.window:
                self._full = None
                return fit
        tried = fit if fit.step == full.step else Fit(full.step, plain=len(turn))
        return shorter(history, turn, tried, effects) or tried


def _starts_with(messages: tuple[Message, ...], start: tuple[Message, ...]) -> bool:
    return messages[: len(start)] == start
