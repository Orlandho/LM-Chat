# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How long a request may get, and what goes without its text before it gets longer (LMCHAT-90).

Every request carries the conversation. Without a limit, a chat costs more with each message until
one day it does not fit, and every message after that costs a failed request first. ``ContextBudget``
looks at each request before it is sent. If it is over the limit, it leaves out what is old, step by
step, until the rest is clearly below the limit:

1. the text of old tool results (``Fit.cleared``), from the oldest on, but not those of the last turn;
2. the oldest turns, which go as an outline (``Fit.outlined``), but not the newest ``WHOLE_TURNS``;
3. the text of the other tool results of earlier turns;
4. the text of the tool results of this turn, and only as far as the window needs it.

The model works with what it read in this turn, and one that has to read the same again may never get
to an answer. So step 4 comes only when the window would have less than a part in ``_LAST_PART`` left
for the answer, whatever the limit is, and the thinking of this turn goes first. It does not come while
the window is only assumed: the server may take much more, and one that does not will refuse. The
results after the model's last answer go whole in every step, also those of a turn that was stopped: the
model has not seen them.

The shorter forms of the safety net (``Fit.step``) are not used here, because they also cut what the
model has not seen. They follow when the server refuses the request or its answer fills the window
(``_window``). If that will happen all the same, nothing is left out before it.

**The limit** is the window of the model minus room for the answer, and never more than ``CEILING``,
whatever the window: with a window of a million tokens nothing would be left out for hours, and every
message would pay for all the ones before. Only what one turn reads can take more. The window is what
the profile says, else what the server says, else what its adapter assumes, or less once the server
refused less. The server is asked once per turn at most, and only about a request that a small window
would not take or a chat that goes shortened: the user can load the model again with a larger window,
and then the chat goes whole again. A server that does not tell is asked once more before the next
request, because Ollama tells only about a model that is loaded, and the first request loads it. Then it
is asked less and less often, because the user may wait seconds for each question.

**The size** of a request is an estimate: its UTF-8 bytes divided by the bytes per token of the last
request, for which the server counted the tokens. Thinking that goes back is added from the reported
output, because a signed block does not show its length.

**The same form lasts.** Going well below the limit at once (``KEPT``) means that the next turns go on
with the same form and only add to it, so what the provider cached still fits. The form is remembered
with the messages that it leaves out: another chat, or this one after an undo of those messages, starts
whole. The user reads a notice the first time, and then only when twice as much is left out.

The work before a request does not grow with the age of the chat: it measures only what is sent. The
exception is the moment when more turns go as an outline, which looks at each earlier turn once.
"""

from __future__ import annotations

import sys
from bisect import bisect_left
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate

from ..domain.events import Done, StreamError
from ..domain.messages import Message, Role
from ..domain.tools import ToolSpec
from ._conversation import OUTLINE_CHARS, Effects, Fit, clear, conversation, outline_of_oldest, seen_in
from .events import HistoryShortened

# Tokens of a request, whatever the window. In ``scripts/measure_context.py``, 30 long turns cost 1.5
# times as much with 100,000 as with 60,000 where nothing is cached, and 1.1 times with Claude, where
# most is read from the cache. A first estimate can be a third too low, and Claude Haiku 5.5 costs five
# times as much for a prompt over 100,000 tokens (``evals/prices.json``): 60,000 stays below that.
CEILING = 60_000
# The part of the room for the conversation that stays in use when something is left out. With less, the
# model forgets more. With more, it happens more often, and what was cached is written again.
KEPT = 0.5
WHOLE_TURNS = 2
_ANSWER_PART = 4  # of the window: this part is for the answer, at most _ANSWER_TOKENS
_ANSWER_TOKENS = 32_000
_LAST_PART = 8  # of the window: with less than this part for the answer, results of this turn go too
# LM Studio, and Ollama with less than 24 GiB of video memory, load a model with 4,096 tokens unless
# told otherwise. A request shorter than this fits there too, so nobody has to be asked.
_ASK_FROM = 3_000
_MOST_PAUSED = 32  # turns without asking a server that did not tell its window again and again
# UTF-8 bytes per token. In the recorded evaluations (``evals/cassettes``) Claude has 2.0 to 2.7 and
# Gemma 2.9 to 4.4; a Chinese character is 3 bytes and about one token.
_FIRST_RATIO = 3.0
_RATIOS = (1.5, 5.0)
_MESSAGE_BYTES = 20  # about what a message or a call takes besides its text
_OUTLINE_PART = 3  # of the room for the conversation: this part at most goes to the outline
_MIN_OUTLINE_CHARS = 800
_OUTLINE_NOTE_BYTES = 1_000  # at most, of the note that starts it and of what it says about each turn

AskWindow = Callable[[], Awaitable[int | None]]
"""The context window of the model, or None if nobody says."""


@dataclass(frozen=True, slots=True)
class _Left:
    """What the requests of a conversation leave out, for its next turn."""

    messages: tuple[Message, ...]  # the first messages, up to the last one that is not sent whole
    fit: Fit
    limit: int


class ContextBudget:
    """What one loop knows about the length of its requests. See the module docstring."""

    def __init__(self, ask: AskWindow, assumed: int, effects: Effects, tools: Sequence[ToolSpec]) -> None:
        self._ask = ask
        self._window = assumed
        self._is_assumed = True  # no server has told or refused anything yet
        self._effects = effects
        self._fixed = sum(
            _length(spec.name) + _length(spec.description) + _length(spec.parameters_json) for spec in tools
        )
        self._system = 0
        self._asked = False  # in this turn, or not worth asking in it
        self._silent = 0  # questions in a row that nobody answered
        self._pause = 0  # turns without a question
        self._left: _Left | None = None
        self._oldest: tuple[tuple[int, int], tuple[Message, ...]] | None = None  # by its place and room
        self._ratio = _FIRST_RATIO
        self._counted = False  # the ratio comes from a server
        self._sent = 0  # bytes of the last request
        self._sent_as = Fit()
        self._thinking = 0  # tokens of this turn's thinking, which goes back with it
        self._told = (0, 0)  # the results and turns of the last notice

    def start(self, history: tuple[Message, ...], system: Message) -> Fit:
        """A turn starts: the form in which its first request carries ``history``."""
        self._asked = self._pause > 0
        self._pause = max(0, self._pause - 1)
        self._thinking = 0
        self._system = _weight(system)
        left = self._left
        if left is None or history[: len(left.messages)] != left.messages:
            self._left, self._oldest, self._told = None, None, (0, 0)
            return Fit()
        self._left = replace(left, messages=history[: len(left.messages)])  # the same objects compare fast
        return left.fit

    def messages(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit
    ) -> tuple[Message, ...]:
        """The messages of the next request after its system message."""
        built = self._built(history, turn, fit)
        if fit != self._sent_as:
            self._sent_as, self._thinking = fit, 0  # the thinking before a change does not go back
        self._sent = self._size(built)
        return built

    def learn(self, end: Done | StreamError) -> None:
        """Correct the estimate with the tokens that the server counted for the last request."""
        usage = end.usage
        if usage is None or usage.input_tokens is None or usage.input_tokens <= self._thinking:
            return
        low, high = _RATIOS
        self._ratio = min(high, max(low, self._sent / (usage.input_tokens - self._thinking)))
        self._counted = True
        if isinstance(end, Done) and any(block.signature for block in end.message.reasoning):
            answer = int(_weight(end.message) / self._ratio)
            self._thinking += max(0, (usage.output_tokens or 0) - answer)

    def refused(self) -> None:
        """The server did not take the last request, so its window is smaller than that.

        This counts as long as the server does not tell the window: ``_limit`` prefers what it says.
        """
        self._window = min(self._window, self._tokens(self._sent))
        self._is_assumed = False

    async def next_fit(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit
    ) -> tuple[Fit, HistoryShortened | None]:
        """The form for the next request, and what to tell the user if it leaves out more than ``fit``."""
        if not history and seen_in(turn) == 0:  # there is nothing old yet
            return fit, None
        size = self._size(self._built(history, turn, fit))
        if self._left is None and self._tokens(size) < _ASK_FROM:
            return fit, None
        limit = await self._limit()
        if self._left is not None and limit > self._left.limit:  # a larger window: start again
            self._left, self._told = None, (0, 0)
            fit = replace(fit, cleared=0, outlined=0, plain=len(turn))
            size = self._size(self._built(history, turn, fit))
        if self._tokens(size) <= limit:
            return fit, None
        shorter = self._shorter(history, turn, fit, limit)
        if not self._is_worth_it(size, self._size(self._built(history, turn, shorter)), limit):
            return fit, None
        messages = (*history, *turn)[: max(shorter.cleared, shorter.outlined)]
        self._left = _Left(messages, replace(shorter, step=0, plain=0), limit)
        return shorter, self._notice(history, turn, shorter)

    # ------------------------------------------------------------------ size

    def _built(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit
    ) -> tuple[Message, ...]:
        """``conversation``, with the outline of the oldest turns made only once."""
        key = (fit.outlined, fit.outline_chars)
        if self._oldest is None or self._oldest[0] != key:
            self._oldest = key, outline_of_oldest(history, fit, self._effects)
        return conversation(history, turn, fit, self._effects, self._oldest[1])

    def _size(self, messages: Iterable[Message]) -> int:
        """The bytes of a request with these messages after its system message."""
        return self._fixed + self._system + sum(map(_weight, messages))

    def _tokens(self, size: int) -> int:
        """About how many tokens a request of ``size`` bytes takes."""
        return int(size / self._ratio) + self._thinking

    async def _limit(self) -> int:
        if not self._asked:
            window = await self._ask()
            self._silent = 0 if window else self._silent + 1
            self._asked = self._silent != 1
            self._pause = min(2**self._silent, _MOST_PAUSED) if self._silent > 1 else 0
            if window:
                self._window, self._is_assumed = window, False
        room = min(self._window // _ANSWER_PART, _ANSWER_TOKENS)
        return min(self._window - room, CEILING)

    def _most(self) -> int:
        """The tokens that a request can take and still leave some of the window for the answer."""
        return sys.maxsize if self._is_assumed else self._window - self._window // _LAST_PART

    def _is_too_long(self, size: int) -> bool:
        """Whether a request of ``size`` bytes surely does not fit the window."""
        return size / (self._ratio if self._counted else _RATIOS[1]) > self._window

    def _is_worth_it(self, before: int, after: int, limit: int) -> bool:
        """Whether going from ``before`` to ``after`` bytes helps.

        Not if the server will refuse the request all the same. Nor if it stays over the limit and
        hardly gets shorter: it would change again, with another notice, in every turn.
        """
        if self._is_too_long(after):
            return False
        tokens = int(after / self._ratio)  # the thinking of this turn does not go back after a change
        if self._tokens(before) > self._most() >= tokens:
            return True
        return after < before and (tokens <= limit or before - after > before // 8)

    # ------------------------------------------------------------------ what to leave out

    def _shorter(self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit, limit: int) -> Fit:
        """``fit`` with more left out, until the request is clearly below ``limit`` or no more can go."""
        fit = replace(fit, plain=len(turn))
        if fit.step:  # all the earlier turns go as an outline already
            if self._tokens(self._size(self._built(history, turn, fit))) <= self._most():
                return fit
            return replace(fit, cleared=max(fit.cleared, len(history) + seen_in(turn)))
        room = max(0, int((limit - self._thinking) * self._ratio) - self._fixed - self._system)
        target = self._fixed + self._system + int(room * KEPT)

        def excess(tried: Fit) -> int:
            return self._size(self._built(history, turn, tried)) - target

        # Positions in these lists count from ``base``, where the outline of the oldest turns ends.
        base = fit.outlined
        rest = (*history[base:], *turn)
        short = [_weight(clear(message, self._effects)) for message in rest]
        saved = [0, *accumulate(_weight(m) - size for m, size in zip(rest, short, strict=True))]
        starts = [i for i, message in enumerate(history[base:]) if i and message.role is Role.USER]
        seen = seen_in(rest)

        def cleared(tried: Fit, end: int) -> Fit:
            """``tried`` with results left out up to ``end``, or as far as it takes."""
            done = max(0, tried.cleared - base)
            enough = saved[done] + excess(tried)
            return replace(tried, cleared=base + bisect_left(saved, enough, done, max(done, end)))

        fit = cleared(fit, min(starts[-1] if starts else 0, seen))
        if (over := excess(fit)) <= 0:
            return fit

        chars = min(OUTLINE_CHARS, max(_MIN_OUTLINE_CHARS, room // _OUTLINE_PART))
        outline = sum(map(_weight, self._oldest[1])) if self._oldest is not None else 0
        added = chars + _OUTLINE_NOTE_BYTES - outline
        ends = starts[: max(0, len(starts) - WHOLE_TURNS + 1)]
        gone = [0, *accumulate(short)]
        if ends and gone[ends[-1]] > added:
            end = ends[min(len(ends) - 1, bisect_left(ends, over + added, key=gone.__getitem__))]
            fit = replace(fit, outlined=base + end, outline_chars=chars, cleared=max(fit.cleared, base + end))
        end = len(history)
        fit = cleared(fit, min(end - base, seen))
        if self._tokens(excess(fit) + target) > self._most():
            target = int(self._most() * self._ratio)
            fit = cleared(fit, seen)
        if end > fit.outlined and self._is_too_long(excess(fit) + target):
            fit = replace(fit, outlined=end, outline_chars=chars, cleared=max(fit.cleared, end))
        return fit

    def _notice(
        self, history: tuple[Message, ...], turn: tuple[Message, ...], fit: Fit
    ) -> HistoryShortened | None:
        """What the user reads about ``fit``: the first time, and each time that twice as much goes."""
        start = len(history) if fit.step else fit.outlined
        old = (*history, *turn)[start : fit.cleared]
        results = sum(clear(message, self._effects) is not message for message in old)
        turns = 0 if fit.step else sum(message.role is Role.USER for message in history[: fit.outlined])
        told_results, told_turns = self._told
        if results < max(1, 2 * told_results) and turns < max(1, 2 * told_turns):
            return None
        self._told = max(results, told_results), max(turns, told_turns)
        return HistoryShortened(fit.step, results=results, turns=turns)


def _length(text: str) -> int:
    """The UTF-8 bytes of ``text``."""
    return len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))


def _weight(message: Message) -> int:
    """About how many bytes ``message`` takes in a request. Reasoning is counted apart (``learn``)."""
    size = _MESSAGE_BYTES + _length(message.content)
    if message.tool_result is not None:
        size += _length(message.tool_result.content)
    for call in message.tool_calls:
        size += _MESSAGE_BYTES + len(call.name) + _length(call.arguments_json)
    return size
