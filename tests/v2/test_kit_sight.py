# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._sight``: a card that comes up is scrolled to, also when its height comes late. It imports no Kit."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from orlandodorival.lm_chat.kit._sight import FRAMES, IntoSight, TooHigh, scroll_for

START, END, STAY = TooHigh

ROOM = 400.0


@pytest.mark.parametrize(
    ("now", "top", "height", "too_high", "scroll"),
    [
        (0, 100, 200, END, 0),  # all of it can be seen
        (50, 100, 200, STAY, 50),
        (0, 300, 200, START, 100),  # its end is below
        (0, 1000, 400, STAY, 1000),
        (500, 300, 200, END, 300),  # it is above
        (0, 0, 100, START, 0),
        (0, 300, 900, START, 300),
        (0, 300, 900, END, 800),
        (70, 300, 900, STAY, 70),
    ],
)
def test_where_to_scroll(now: float, top: float, height: float, too_high: TooHigh, scroll: float) -> None:
    assert scroll_for(now, ROOM, top, height, too_high) == scroll


class Part:
    """A part of a page, where it was drawn last."""

    def __init__(self, page: Page, top: float, heights: Iterator[float]) -> None:
        self._page = page
        self._top = top
        self._heights = heights
        self.screen_position_y = 0.0
        self.computed_height = 0.0

    def draw(self) -> None:
        self.screen_position_y = 50 + self._top - self._page.drawn
        self.computed_height = next(self._heights, self.computed_height)


class Page:
    """What scrolls, as omni.ui does it: what is set now is drawn in the next frame."""

    def __init__(self, top: float, *heights: float) -> None:
        self.scroll_y = 0.0
        self.scroll_y_max = 2000 - ROOM
        self.drawn = 0.0
        self.screen_position_y = 50.0
        self.computed_height = ROOM
        self.scrolls: list[float] = []
        self.content = Part(self, 0, iter((2000.0,)))
        self.card = Part(self, top, iter(heights))
        self.into_sight = IntoSight(self, self.content, self.next_frame)

    async def next_frame(self) -> None:
        await asyncio.sleep(0)
        self.content.draw()
        self.card.draw()
        self.drawn = self.scroll_y = min(self.scroll_y, self.scroll_y_max)
        self.scrolls.append(self.scroll_y)

    async def settle(self) -> None:
        for _ in range(2 * FRAMES):
            await asyncio.sleep(0)
        assert not self.into_sight.busy


async def test_a_card_whose_texts_get_their_height_later_is_all_in_sight() -> None:
    page = Page(500, 0, 60, 60, 220)
    page.into_sight.bring(page.card, END)
    assert page.into_sight.busy
    await page.settle()
    assert page.scroll_y == 500 + 220 - ROOM
    assert len(page.scrolls) == FRAMES
    assert sorted(set(page.scrolls)) == [0, 160, 320]  # it never goes further than it has to


async def test_a_card_that_gets_too_high_shows_what_it_was_asked_for() -> None:
    for too_high, scroll in ((START, 500), (END, 500 + 900 - ROOM), (STAY, 160)):
        page = Page(500, 60, 900)
        page.into_sight.bring(page.card, too_high)
        await page.settle()
        assert page.scroll_y == scroll


async def test_the_next_card_takes_over_and_stop_leaves_the_scroll_as_it_is() -> None:
    page = Page(500, 200)
    other = Part(page, 0, iter((100.0,)))
    page.into_sight.bring(page.card, END)
    page.into_sight.bring(other, END)
    await page.settle()
    assert page.scroll_y == 0
    page.into_sight.bring(page.card, END)
    page.into_sight.stop()
    assert not page.into_sight.busy
    await asyncio.sleep(0)
    assert page.scroll_y == 0


async def test_a_user_who_scrolls_meanwhile_is_left_alone() -> None:
    page = Page(500, 60, 60, 60, 220)
    page.into_sight.bring(page.card, END)
    for _ in range(3):
        await asyncio.sleep(0)
    assert page.scroll_y == 160
    page.scroll_y = 40
    await page.settle()
    assert page.scroll_y == 40


async def test_what_omniverse_does_not_scroll_to_yet_is_no_scroll_of_the_user() -> None:
    page = Page(500, 220)
    page.scroll_y_max = 100
    page.into_sight.bring(page.card, END)
    for _ in range(3):
        await asyncio.sleep(0)
    assert page.drawn == 100
    page.scroll_y_max = 2000 - ROOM
    await page.settle()
    assert page.scroll_y == 500 + 220 - ROOM


async def test_a_card_that_is_never_drawn_scrolls_nowhere() -> None:
    page = Page(500)
    page.into_sight.bring(page.card, START)
    await page.settle()
    assert page.scroll_y == 0
