# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the window draws of a chat: messages, and folded lines for the rest. No Kit import: pytest covers it.

``TranscriptPlan`` hears what happens in the chat, turns it into the blocks of ``_transcript``, and puts them
into items, which a ``Canvas`` draws, in Kit ``window._TranscriptCanvas``. An ``Item`` is one of these:

- ``CARD``: what the user sent.
- ``TEXT``: an answer, an error or a notice, which starts with "Note:". The headings "You" and "Assistant" are
  blocks that no item draws: the card says it. An answer is drawn without its Markdown, in segments
  (``Item.segments``, ``_markdown``). All the rest is drawn as it is.
  What the user sent and the answers have a small button that copies their text (``Item.message``).
- ``STEPS``: the tool calls and results that follow each other, in one folded line, such as "Read the stage, 2
  steps". The words come from what the tools can do and from how each call ended (``_did``). They are the same
  while a turn runs and when its chat is opened again.
- ``THOUGHT``: the reasoning of one answer, in a folded line too: "Thinking...", then "Thought for 12 s". A
  saved chat does not show it again.

What is in a folded line is drawn only when the user unfolds it. Before, each tool call and each result was a
label of its own, however long, so the window makes fewer widgets for a chat with tools (``Item.widgets``).
omni.ui adds some of its own to each ``ui.CollapsableFrame``, for its header. NVIDIA does not document how
many, so they are not counted.

What went wrong in the last turn, or which limit ended it, is in a card below the chat, with buttons
(``problems``). The next turn takes the card away, and leaves its details here, as an error or a notice. But
if it is the same message again, and the turn that failed has nothing else, it takes the place of that turn:
the message is there once, as in the saved chat.

Streamed text goes to the item that is there already, whatever the number of its pieces. To draw a long answer
takes longer than a piece needs to come, and Omniverse waits meanwhile. So the plan rests between two drawings
for ``_REST`` times as long as the last one took, and what came then is drawn with the next piece, or with
whatever comes after the text. The reasoning of a
round stays one item too, also if the model goes back to it in the middle of its answer.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from enum import StrEnum
from typing import NamedTuple, Protocol

from ..agent.events import (
    AgentEvent,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    TemperatureLeftOut,
    ToolCallFinished,
    ToolCallStarted,
    TurnFinished,
    answer_notice,
    left_out_text,
    retry_text,
    shortened_text,
)
from ..app.problems import END_NOTICES, error_text
from ..domain.events import ReasoningDelta, TextDelta
from ..domain.messages import Message
from ..domain.tools import ToolEffect
from ._display import CHARACTER_PX, fitted
from ._markdown import Look, Segment, segments
from ._transcript import (
    CARD_WIDGETS,
    MCP_PREFIX,
    PYTHON_TOOL,
    Block,
    Step,
    answer_blocks,
    answer_widgets,
    call_block,
    result_blocks,
    saved_blocks,
    shortened,
    user_blocks,
)

_NOT_IN_A_NAME = re.compile(r"[^\w.-]+")
_MINUTE = 60
_REST = 9


class Shape(StrEnum):
    """How an item is drawn."""

    CARD = "card"
    TEXT = "text"
    STEPS = "steps"
    THOUGHT = "thought"


_SHAPES = {
    "user": Shape.CARD,
    "reasoning": Shape.THOUGHT,
    "tool": Shape.STEPS,
    "tool_result": Shape.STEPS,
    "tool_error": Shape.STEPS,
    "untrusted_notice": Shape.STEPS,
    "untrusted": Shape.STEPS,
}
"""The shape for each kind of block. The others are a ``TEXT``."""


class Item:
    """One thing on the screen, and its blocks. ``active``: a call runs in it, or the model is thinking."""

    def __init__(self, shape: Shape) -> None:
        self.shape = shape
        self.blocks: list[Block] = []
        self.active = False

    @property
    def folds(self) -> bool:
        """Whether it is a folded line. Else its ``text`` is what is drawn."""
        return self.shape in (Shape.STEPS, Shape.THOUGHT)

    @property
    def lead(self) -> str:
        """What the window writes before a notice, which only its color would tell from an answer."""
        return "Note: " if self.blocks[-1].kind in ("notice", "older") else ""

    @property
    def text(self) -> str:
        """The text of a message or a notice. That of its heading is not drawn."""
        return self.lead + self.blocks[-1].text

    @property
    def segments(self) -> tuple[Segment, ...]:
        """What is drawn of its text. Only an answer can have more than one, or look different from it."""
        is_answer = self.blocks[-1].kind == "assistant"
        return segments(self.blocks[-1].text) if is_answer else (Segment(Look.TEXT, self.text),)

    @property
    def message(self) -> str | None:
        """The text that "Copy" copies: all of the message, as received up to now. None: it has no button."""
        block = self.blocks[-1] if self.blocks else None
        return block.text if block is not None and block.kind in ("user", "assistant") else None

    @property
    def widgets(self) -> int:
        """How many omni.ui widgets the window makes for it, folded."""
        if self.shape is Shape.CARD:
            return CARD_WIDGETS
        return 1 if self.message is None else answer_widgets(self.message)

    def title(self, width: float) -> str:
        """The folded line, in ``width`` points. How many steps there were, and failed, is never cut."""
        if self.shape is Shape.THOUGHT:
            return "Thinking..." if self.active else f"Thought for {_duration(self.blocks[-1].seconds)}"
        steps = list(_steps(self.blocks))
        if self.active and (running := [step for step in steps if step.failed is None]):
            return fitted(f"{_words(running[-1]).doing}...", width)
        failed = sum(step.failed is not False for step in steps)
        count = f", {len(steps)} step{'' if len(steps) == 1 else 's'}"
        if failed:
            count += f", {failed} failed"
        return fitted(_did(steps), width - len(count) * CHARACTER_PX) + count


def _steps(blocks: Iterable[Block]) -> Iterator[Step]:
    """Each tool call in ``blocks`` once, with how it ended. ``failed`` None: nothing says that it ended.

    A call that was refused before it could run has a result only. Some models give two calls the same id.
    """
    steps: list[Step] = []
    for step in (block.step for block in blocks if block.step is not None):
        same = (i for i, s in enumerate(steps) if s.failed is None and s.call_id == step.call_id)
        started = None if step.failed is None else next(same, None)
        if started is None:
            steps.append(step)
        else:
            steps[started] = replace(steps[started], failed=step.failed)
    yield from steps


def _name(step: Step) -> str:
    """Who did it: the MCP server, or the tool if it is not of one. The model can write anything as a name."""
    name = step.tool
    if name.startswith(MCP_PREFIX):
        name = name.removeprefix(MCP_PREFIX).split("__")[0]
    return _NOT_IN_A_NAME.sub("_", name) or "a tool"


class _Words(NamedTuple):
    """How a folded line names a kind of step: while it runs, after it, and after "tried to"."""

    doing: str
    did: str
    do: str


_ON_THE_STAGE = {
    ToolEffect.READ: _Words("Reading the stage", "read the stage", "read the stage"),
    ToolEffect.WRITE: _Words("Changing the stage", "changed the stage", "change the stage"),
}
_BY_TOOL = {
    PYTHON_TOOL: _Words("Running Python", "ran Python", "run Python"),
    "find_omniverse_functions": _Words(
        "Looking up what Omniverse can do", "looked up what Omniverse can do", "look up what Omniverse can do"
    ),
    "set_view": _Words("Changing the view", "changed the view", "change the view"),
    "run_omniverse_function": _Words(
        "Using a function of Omniverse", "used a function of Omniverse", "use a function of Omniverse"
    ),
    "scene_file": _Words("Opening or saving", "opened or saved a scene", "open or save a scene"),
}


def _words(step: Step) -> _Words:
    if words := _BY_TOOL.get(step.tool):
        return words
    if step.effect is not None and (words := _ON_THE_STAGE.get(step.effect)):
        return words
    name = _name(step)
    return _Words(f"Using {name}", f"used {name}", f"use {name}")


def _did(steps: Sequence[Step]) -> str:
    """What ``steps`` did, the stage first. What failed every time was only tried."""
    worked: dict[_Words, bool] = {}
    for step in steps:
        words = _words(step)
        worked[words] = worked.get(words, False) or step.failed is False
    if _ON_THE_STAGE[ToolEffect.WRITE] in worked:  # that the model read the stage first goes without saying
        worked.pop(_ON_THE_STAGE[ToolEffect.READ], None)
    in_order = sorted(worked, key=lambda words: words not in _ON_THE_STAGE.values())
    text = ", ".join(words.did if worked[words] else f"tried to {words.do}" for words in in_order)
    return text[:1].upper() + text[1:]


def _duration(seconds: float) -> str:
    whole = max(round(seconds), 1)
    minutes, rest = divmod(whole, _MINUTE)
    if not minutes:
        return f"{rest} s"
    return f"{minutes} min {rest} s" if rest else f"{minutes} min"


def items_of(blocks: Iterable[Block]) -> list[Item]:
    """``blocks`` as items: a heading goes with its message, and steps that follow each other are one."""
    items: list[Item] = []
    headings: list[Block] = []
    for block in blocks:
        if block.kind == "role":
            headings.append(block)
            continue
        shape = _SHAPES.get(block.kind, Shape.TEXT)
        if not (shape is Shape.STEPS and items and items[-1].shape is Shape.STEPS):
            items.append(Item(shape))
        items[-1].blocks += (*headings, block)
        headings.clear()
    return items


class Canvas(Protocol):
    """Where the items are drawn, from top to bottom."""

    def clear(self) -> None:
        """Take everything away."""
        ...

    def add(self, item: Item) -> None:
        """Draw ``item`` under the others, folded if it folds, and scroll to it."""
        ...

    def changed(self, item: Item) -> None:
        """Bring what is drawn of ``item`` up to date: its last text, its blocks or its folded line."""
        ...


class TranscriptPlan:
    """The items of the chat on the screen. ``clock`` gives the time in seconds."""

    def __init__(self, canvas: Canvas, clock: Callable[[], float] = time.monotonic) -> None:
        self._canvas = canvas
        self._clock = clock
        self._items: list[Item] = []
        self._answer: Item | None = None  # of this round, as the next two
        self._thought: Item | None = None
        self._thinking_since: float | None = None
        self._calling: Item | None = None  # the steps with the last call that started
        self._in_the_card: list[Block] = []  # what comes here when the card goes
        self._late: Item | None = None  # it has text that is not drawn yet
        self._rests_until = -math.inf
        self._start = 0  # how many items there were when the turn started, with its message
        self._has_only_the_message = False  # the last turn, which failed

    @property
    def items(self) -> tuple[Item, ...]:
        """Everything that is drawn, in order."""
        return tuple(self._items)

    def clear(self) -> None:
        """Forget everything, and leave the canvas as it is."""
        self._items.clear()
        self._in_the_card.clear()
        self._late = None
        self._start, self._has_only_the_message = 0, False
        self._answer = self._thought = self._calling = None
        self._thinking_since = None

    # What happens in the chat

    def show_messages(self, messages: Sequence[Message]) -> None:
        """Draw a saved chat, or an empty one, in place of everything. See ``saved_blocks``."""
        blocks = saved_blocks(messages)
        self._draw(shortened(blocks) or blocks)

    def turn_started(self, text: str, *, again: bool = False) -> None:
        """The user sent ``text``. The oldest turns make room for this one if there are too many.

        ``again``: see ``ChatView.turn_started``.
        """
        self._turn_over()
        said, self._in_the_card = self._in_the_card, []
        is_there = again and self._has_only_the_message
        for block in () if is_there else said:
            self._add((block,))
        newest = shortened([block for item in self._items for block in item.blocks])
        if newest is not None:
            self._draw(newest)
        if not is_there:
            self._add(user_blocks(text))
        self._start, self._has_only_the_message = len(self._items), False

    def show_event(self, event: AgentEvent) -> None:
        """Draw what ``event`` of the running turn brings."""
        if isinstance(event, TextDelta):
            self._stop_thinking()
            if self._answer is None:
                self._answer = self._add(answer_blocks(event.text))
            else:
                self._append(self._answer, event.text)
        elif isinstance(event, ReasoningDelta):
            self._think(event.text)
        elif isinstance(event, RoundStarted):
            self._round_over()
        elif isinstance(event, RetryScheduled):
            self.notice(retry_text(event))
        elif isinstance(event, TemperatureLeftOut):
            self.notice(left_out_text(event))
        elif isinstance(event, HistoryShortened):
            self._round_over()  # what the request that did not fit had shown stays above the notice
            self.notice(shortened_text(event))
        elif isinstance(event, ToolCallStarted):
            self._stop_thinking()
            self._calling = self._add((call_block(event.call, event.effect),), active=True)
        elif isinstance(event, ToolCallFinished):
            self._stop_thinking()
            self._finish_call(result_blocks(event.result))
        else:
            self._end_turn(event)

    def turn_stopped(self) -> None:
        """The user stopped the turn."""
        self._turn_over()
        self.notice("Stopped by the user.")

    def turn_failed(self, message: str) -> None:
        """A bug ended the turn."""
        self._turn_over()
        self._in_the_card.append(Block("error", message, "error"))
        self._has_only_the_message = len(self._items) == self._start

    def notice(self, text: str) -> None:
        """Say something about the app or the turn."""
        self._add((Block("notice", text, "notice"),))

    # How the items change

    def _draw(self, blocks: Iterable[Block]) -> None:
        self.clear()
        self._canvas.clear()
        for item in items_of(blocks):
            self._canvas.add(item)
            self._items.append(item)

    def _add(self, blocks: Sequence[Block], *, active: bool = False) -> Item:
        """Draw ``blocks``, which are one item. Steps go to the line above, if it has steps."""
        self._draw_late()
        (item,) = items_of(blocks)
        last = self._items[-1] if self._items else None
        if last is not None and last.shape is item.shape is Shape.STEPS:
            last.blocks += item.blocks
            last.active = active
            self._canvas.changed(last)
            return last
        item.active = active
        self._canvas.add(item)
        self._items.append(item)
        return item

    def _append(self, item: Item, text: str) -> None:
        # As received: a surrogate pair can be split between two deltas.
        block = item.blocks[-1]
        item.blocks[-1] = replace(block, text=block.text + text)
        if self._late is not item:
            self._draw_late()
        self._late = item
        if self._clock() >= self._rests_until:
            self._draw_late()

    def _draw_late(self) -> None:
        """Draw the text that came and is not drawn yet, if there is some."""
        item, self._late = self._late, None
        if item is None:
            return
        start = self._clock()
        self._canvas.changed(item)
        end = self._clock()
        self._rests_until = end + _REST * (end - start)

    def _finish_call(self, blocks: Sequence[Block]) -> None:
        """Add the result of a call to where the call is, also if a notice came between them."""
        item, self._calling = self._calling, None
        if item is None:  # it did not run
            self._add(blocks)
            return
        item.blocks += blocks
        item.active = False
        self._canvas.changed(item)

    def _think(self, text: str) -> None:
        if not text:  # only the signature of what came before, or of reasoning that the provider hides
            return
        if self._thinking_since is None:
            self._thinking_since = self._clock()
        if self._thought is None:
            self._thought = self._add((Block("reasoning", text, "reasoning"),), active=True)
        else:
            self._thought.active = True
            self._append(self._thought, text)

    def _stop_thinking(self) -> None:
        item, since = self._thought, self._thinking_since
        if item is None or since is None:
            return
        self._thinking_since = None
        block = item.blocks[-1]
        item.blocks[-1] = replace(block, seconds=block.seconds + self._clock() - since)
        item.active = False
        self._canvas.changed(item)

    def _round_over(self) -> None:
        self._draw_late()
        self._stop_thinking()
        self._answer = self._thought = None

    def _turn_over(self) -> None:
        """Nothing runs any more. A call without a result did not end well."""
        self._round_over()
        item, self._calling = self._calling, None
        if item is not None:
            item.active = False
            self._canvas.changed(item)

    def _end_turn(self, event: TurnFinished) -> None:
        self._turn_over()
        if event.error is not None:
            self._in_the_card.append(Block("error", error_text(event.error), "error"))
        if limit := END_NOTICES.get(event.reason):
            self._in_the_card.append(Block("notice", limit, "notice"))
        if notice := answer_notice(event):
            self.notice(notice)
        self._has_only_the_message = event.error is not None and len(self._items) == self._start
