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
        # A Frame rebuilds on the next layout, so a click on a button of a card can take the card away. It is
        # never hidden, because then it may not rebuild, and keep the old cards.
        self._frame = ui.Frame(height=0, build_fn=self._build)

    @property
    def shown(self) -> bool:
        """Whether there is a card."""
        return bool(self._problems)

    def show(self, problems: Sequence[Problem]) -> None:
        """Draw ``problems`` in place of what was there, and scroll to the end."""
        self._problems = tuple(problems)
        self._cards.clear()
        self._frame.rebuild()

    def scroll_here(self) -> None:
        """Bring the last card into view, with its buttons. One that is not drawn yet does it by itself."""
        if self._cards:
            self._bring(self._cards[-1], TooHigh.END)

    def destroy(self) -> None:
        """Let go of the callbacks: those of the widgets refer to this object, and its own to the window."""
        self._problems = ()
        self._cards.clear()
        self._frame.destroy()
        self._try_again, self._open_settings, self._bring = _nothing, None, _stay

    def _build(self) -> None:
        # Also with no card: a Frame has one child, and what is built takes the place of the one before.
        self._cards.clear()
        with ui.VStack(height=0, spacing=10):
            for number, problem in enumerate(self._problems):
                self._build_card(number, problem)
        self.scroll_here()

    def _build_card(self, number: int, problem: Problem) -> None:
        self._cards.append(ui.ZStack(height=0, identifier="lm_chat_problem"))
        with self._cards[-1]:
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
                        self._build_buttons(problem)
                    ui.Spacer(width=_PADDING)
                ui.Spacer(height=_PADDING)

    def _on_details(self, number: int, _collapsed: bool) -> None:
        self._bring(self._cards[number], TooHigh.STAY)

    def _build_buttons(self, problem: Problem) -> None:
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
