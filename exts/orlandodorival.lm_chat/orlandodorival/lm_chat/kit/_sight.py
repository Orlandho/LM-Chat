# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scrolls to a card that has just come up, so that its buttons can be seen. No Kit import: pytest covers it.

omni.ui knows how high a text is only once it has drawn it, and that takes a few frames. So ``IntoSight``
looks where the card is in each of the next ``FRAMES``, and scrolls again if that is another place. It does
not use ``scroll_here_y``, which scrolls once, to the widget as it is at that moment. If the user scrolls
meanwhile, it stops. The question about a change has looks of its own, for as long as it waits
(``app.window_approval``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Protocol

FRAMES = 10
_SAME_PLACE = 0.5


class Drawn(Protocol):
    """A widget of omni.ui, as it was drawn last."""

    @property
    def screen_position_y(self) -> float:
        """Its top."""
        ...

    @property
    def computed_height(self) -> float:
        """Its height."""
        ...


class Scrolling(Drawn, Protocol):
    """A ``ui.ScrollingFrame``."""

    scroll_y: float

    @property
    def scroll_y_max(self) -> float:
        """How far it can scroll."""
        ...


class TooHigh(Enum):
    """What to show of a card that is higher than what can be seen at once."""

    START = "start"
    END = "end"
    STAY = "stay"
    """What can be seen now."""


def scroll_for(now: float, room: float, top: float, height: float, too_high: TooHigh) -> float:
    """How far to scroll to see a card. It is ``now`` if all of the card can be seen.

    ``top`` is where the card begins in what scrolls, and ``room`` the height of what can be seen at once.
    """
    end = top + height - room
    if height <= room:
        return max(end, min(now, top), 0.0)
    return {TooHigh.START: top, TooHigh.END: end, TooHigh.STAY: now}[too_high]


class IntoSight:
    """Brings a card of ``scroll`` into sight. ``content`` is all that scrolls in it.

    ``next_frame`` waits until the next one is drawn.
    """

    def __init__(
        self, scroll: Scrolling, content: Drawn, next_frame: Callable[[], Awaitable[object]]
    ) -> None:
        self._scroll = scroll
        self._content = content
        self._next_frame = next_frame
        self._task: asyncio.Task[None] | None = None

    @property
    def busy(self) -> bool:
        """Whether it still looks after a card."""
        return self._task is not None and not self._task.done()

    def bring(self, card: Drawn, too_high: TooHigh) -> None:
        """Bring all of ``card`` into sight, or what ``too_high`` says of it."""
        self.stop()
        self._task = asyncio.ensure_future(self._bring(card, too_high))

    def stop(self) -> None:
        """Leave the scroll as it is. The widgets may go away."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    async def _bring(self, card: Drawn, too_high: TooHigh) -> None:
        last: float | None = None  # where it left the scroll
        for _ in range(FRAMES):
            await self._next_frame()
            if not card.computed_height:
                continue  # not drawn yet
            now = self._scroll.scroll_y
            # omni.ui moves it to its end if that is nearer. Anything else was the user.
            is_at_the_end = now >= self._scroll.scroll_y_max - _SAME_PLACE
            if last is not None and abs(now - last) > _SAME_PLACE and not is_at_the_end:
                return
            top = card.screen_position_y - self._content.screen_position_y
            wanted = scroll_for(now, self._scroll.computed_height, top, card.computed_height, too_high)
            if abs(wanted - now) > _SAME_PLACE:
                self._scroll.scroll_y = wanted
            last = wanted
