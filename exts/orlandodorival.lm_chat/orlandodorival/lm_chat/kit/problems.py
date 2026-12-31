# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The cards at the end of the chat about what went wrong (omni.ui, LMCHAT-133).

``ProblemCards`` only draws ``app.problems.Problem`` and passes the clicks on. What a card says, which ones
there are and what "Try again" does is decided there and in ``app.chat``, without Kit, where pytest covers it.

A card is text that wraps, so it needs no width. "Open settings" is there only if a setting can help and if
somebody gave it something to do. The buttons come into sight with the card, and when its details unfold if
there is room for all of it (``_sight``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from omni import ui

from ..app.panel_state import Tab
from ..app.problems import Problem, Retry
from ._display import displayable
from ._sight import Drawn, TooHigh

_PADDING = 12
_GAP = 8


def _text(text: str, name: str, identifier: str) -> None:
    ui.Label(
        displayable(text),
        name=name,
        word_wrap=True,
        hide_text_after_hash=False,
        height=0,
        identifier=identifier,
    )


def _nothing(_problem: Problem) -> None:
    """What "Try again" does once nobody listens."""


def _stay(_card: Drawn, _too_high: TooHigh) -> None:
    """Where the chat scrolls to once it is gone."""


class ProblemCards:
    """A card for each problem, created in the current omni.ui container. None: it takes no room.

    ``try_again`` gets the problem of the card, and ``open_settings`` the tab with what can help. ``bring``
    scrolls the chat to a card (``IntoSight.bring``).
    """

    def __init__(
        self,
        try_again: Callable[[Problem], None],
        open_settings: Callable[[Tab], None] | None,
        bring: Callable[[Drawn, TooHigh], None],
    ) -> None:
        self._try_again = try_again
        self._open_settings = open_settings
        self._bring = bring
        self._problems: tuple[Problem, ...] = ()
        self._cards: list[Any] = []  # their widgets, one for each problem
        self._is_new = False  # nobody has scrolled to the last one
        self._drawing: asyncio.Handle | None = None
        # No Frame with a build_fn: omni.ui builds one only where the user can see it, and the end of a long
        # chat is out of sight. So a card would not be there for ``bring``, nor for the user.
        self._column = ui.VStack(height=0, spacing=10)

    @property
    def shown(self) -> tuple[Problem, ...]:
        """The problems that have a card."""
        return self._problems

    def show(self, problems: Sequence[Problem]) -> None:
        """Draw ``problems`` in place of what was there, and scroll to the end.

        Not at once: this can come from the click on a button of a card, and omni.ui takes nothing away from
        what it is drawing.
        """
        self._problems = tuple(problems)
        self._cards.clear()
        if self._drawing is None:
            self._drawing = asyncio.get_event_loop().call_soon(self._draw)

    def scroll_here(self) -> None:
        """Bring the last card into view, with its buttons. One that is not drawn yet does it by itself."""
        if self._cards:
            self._bring(self._cards[-1], TooHigh.END)

    def destroy(self) -> None:
        """Let go of the callbacks: those of the widgets refer to this object, and its own to the window."""
        if self._drawing is not None:
            self._drawing.cancel()
            self._drawing = None
        self._problems = ()
        self._cards.clear()
        self._column.destroy()
        self._try_again, self._open_settings, self._bring = _nothing, None, _stay

    def _draw(self) -> None:
        self._drawing = None
        self._column.clear()
        self._column.visible = bool(self._problems)  # else omni.ui may keep the room of the cards before
        self._is_new = bool(self._problems)
        with self._column:
            for number, problem in enumerate(self._problems):
                self._draw_card(number, problem)

    def _on_size(self) -> None:
        """A card has a size now, or another one. None has one while the user is in the settings."""
        if self._is_new:
            self._is_new = False
            self.scroll_here()

    def _draw_card(self, number: int, problem: Problem) -> None:
        card = ui.ZStack(
            height=0, identifier="lm_chat_problem", computed_content_size_changed_fn=self._on_size
        )
        self._cards.append(card)
        with card:
            ui.Rectangle(name="problem")
            with ui.VStack(height=0):
                ui.Spacer(height=_PADDING)
                with ui.HStack(height=0):
                    ui.Spacer(width=_PADDING)
                    with ui.VStack(height=0, spacing=_GAP):
                        _text(problem.text, "problem", "lm_chat_problem_text")
                        if problem.note:
                            _text(problem.note, "problem", "lm_chat_problem_note")
                        details = ui.CollapsableFrame(
                            "Details",
                            name="problem",
                            collapsed=True,
                            height=0,
                            identifier="lm_chat_problem_fold",
                        )
                        details.set_collapsed_changed_fn(partial(self._on_details, number))
                        with details:
                            _text(problem.detail, "problem_detail", "lm_chat_problem_detail")
                        self._draw_buttons(problem)
                    ui.Spacer(width=_PADDING)
                ui.Spacer(height=_PADDING)

    def _on_details(self, number: int, _collapsed: bool) -> None:
        if number < len(self._cards):  # else other cards are about to take its place
            self._bring(self._cards[number], TooHigh.STAY)

    def _draw_buttons(self, problem: Problem) -> None:
        tab, open_settings = problem.fix, self._open_settings
        with ui.HStack(height=30, spacing=_GAP):
            ui.Spacer()
            if tab is not None and open_settings is not None:
                ui.Button(
                    "Open settings",
                    name="problem",
                    width=110,
                    identifier="lm_chat_open_settings",
                    clicked_fn=partial(open_settings, tab),
                )
            if problem.retry is not Retry.NOTHING:
                ui.Button(
                    "Try again",
                    name="problem",
                    width=90,
                    identifier="lm_chat_try_again",
                    clicked_fn=partial(self._try_again, problem),
                )
