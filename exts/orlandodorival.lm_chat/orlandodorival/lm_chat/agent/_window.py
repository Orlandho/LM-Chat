# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An answer that fills the model's context window, and the requests after it (LMCHAT-110).

A conversation that fits, but leaves little room for the answer, gives no error. LM Studio stops
the answer where the context ends and says ``finish_reason: "length"``, the same as for an output
limit. Every later message then got a cut answer too, with a notice about the wrong limit.

``WindowWatch`` does two things about it:

- When such an answer ends, it asks the provider for the context that the model has now. If the
  tokens of the request and the answer reach it, the window ended the answer.
- It remembers the conversation that filled the window, and how long it was. A request that goes
  on with the same conversation, and is not shorter than that, cannot fit any better. So it goes
  in the next shorter form (``_conversation``) from the start, also in later turns. Another chat
  is not affected. Nor is this one once the model has a larger window: the user can load it again
  with more context.

A model can also think without end, and only the window stops it. If that took more of the window
than the request (``fills_window``), the conversation is not to blame. A shorter request would take
as long and end the same way, so none is sent, and the chat goes on whole.

An answer that ends by length stays one of an output limit when the provider does not know the
window or reports no usage.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..domain.errors import ProviderErrorKind
from ..domain.events import Done, FinishReason, StreamError, Usage
from ..domain.messages import Message
from ..providers.base import ChatProvider
from ._conversation import Effects, Fit, shorter, size_at

NO_ROOM_TEXT = "the model's context window was full before any answer; thinking counts too"
# Servers do not count alike: an example in LM Studio's documentation reports 9 tokens for a limit of 10.
# https://github.com/lmstudio-ai/docs/blob/main/1_developer/2_rest/endpoints.mdx
_COUNT_SLACK = 8


@dataclass(frozen=True, slots=True)
class _Full:
    """A conversation that filled the window: its messages, the step they went at, and the window."""

    messages: tuple[Message, ...]
    step: int
    size: int  # characters of the messages as they went, and of the answer if that took most of the window
    window: int | None  # None when the provider does not tell


def fills_window(usage: Usage | None) -> bool:
    """Whether a request took at least as much of the window as the answer that ended there.

    ``usage`` None, or without a count: yes, because a server that refuses a request reports none.
    """
    if usage is None or usage.input_tokens is None or usage.output_tokens is None:
        return True
    return usage.input_tokens >= usage.output_tokens


class WindowWatch:
    """What one loop knows about the context window of its model."""

    def __init__(self, provider: ChatProvider, model: str, effects: Effects) -> None:
        self._provider = provider
        self._model = model
        self._effects = effects
        self._full: _Full | None = None

    async def end_of(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit, end: Done | StreamError
    ) -> Done | StreamError:
        """``end``, which ended the answer to these messages sent as ``fit`` says, with the right cause.

        If it blames the output limit and it was the window, it names the window instead.
        """
        window: int | None = None
        text = end.message.content if isinstance(end, Done) else ""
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
        is_long = fills_window(end.usage)
        if is_full and (is_long or text):
            size = size_at(history, turn, fit, self._effects) + (0 if is_long else len(text))
            self._full = _Full((*history, *turn), fit.step, size, window)
        return end

    async def _reached(self, usage: Usage | None) -> int | None:
        """The window of the model if ``usage`` reaches it; None if it does not, or nobody says."""
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return None
        window = await self._provider.context_window(self._model)
        used = usage.input_tokens + usage.output_tokens
        return window if window is not None and used + _COUNT_SLACK >= window else None

    async def next_fit(self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit) -> Fit:
        """``fit``, or a shorter one if these messages go on with those that filled the window."""
        full = self._full
        if full is None or fit.step > full.step or not _starts_with((*history, *turn), full.messages):
            return fit
        if full.window is not None:
            window = await self._provider.context_window(self._model)
            if window is not None and window > full.window:
                self._full = None
                return fit
        # A later turn does not have to go as short if the long tool results of the full one are gone.
        # But if it were only a little shorter than what filled the window, its answer could be cut too.
        limit = full.size if fit.step == full.step else full.size * 3 // 4
        tried = fit
        for step in range(fit.step, full.step + 1):
            tried = fit if step == fit.step else Fit(step, plain=len(turn))
            if size_at(history, turn, tried, self._effects) < limit:
                return tried
        return shorter(history, turn, tried, self._effects) or tried


def _starts_with(messages: tuple[Message, ...], start: tuple[Message, ...]) -> bool:
    return messages[: len(start)] == start
