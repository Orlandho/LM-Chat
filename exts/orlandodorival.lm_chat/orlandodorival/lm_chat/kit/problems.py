# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The cards at the end of the chat about what went wrong (omni.ui, LMCHAT-133).

``ProblemCards`` only draws ``app.problems.Problem`` and passes the clicks on. What a card says, which ones
there are and what "Try again" does is decided there and in ``app.chat``, without Kit, where pytest covers it.

A card is text that wraps, so it needs no width. "Open settings" is there only if a setting can help and if
somebody gave it something to do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

from omni import ui

from ..app.panel_state import Tab
from ..app.problems import Problem, Retry
from ._display import displayable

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


class ProblemCards:
    """A card for each problem, created in the current omni.ui container. None: it takes no room.

    ``try_again`` gets the problem of the card, and ``open_settings`` the tab with what can help.
    """

    def __init__(
        self, try_again: Callable[[Problem], None], open_settings: Callable[[Tab], None] | None
    ) -> None:
        self._try_again = try_again
        self._open_settings = open_settings
        self._problems: tuple[Problem, ...] = ()
        self._last: Any = None  # the last widget of the last card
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
        self._last = None
        self._frame.rebuild()

    def scroll_here(self) -> None:
        """Bring the buttons of the last card into view. One that is not drawn yet does it by itself."""
        if self._last is not None:
            self._last.scroll_here_y(1.0)

    def destroy(self) -> None:
        """Let go of the callbacks: those of the widgets refer to this object, and its own to the window."""
        self._problems = ()
        self._last = None
        self._frame.destroy()
        self._try_again, self._open_settings = _nothing, None

    def _build(self) -> None:
        # Also with no card: a Frame has one child, and what is built takes the place of the one before.
        with ui.VStack(height=0, spacing=10):
            for problem in self._problems:
                self._build_card(problem)
        self.scroll_here()

    def _build_card(self, problem: Problem) -> None:
        with ui.ZStack(height=0, identifier="lm_chat_problem"):
            ui.Rectangle(name="problem")
            with ui.VStack(height=0):
                ui.Spacer(height=_PADDING)
                with ui.HStack(height=0):
                    ui.Spacer(width=_PADDING)
                    with ui.VStack(height=0, spacing=_GAP):
                        _text(problem.text, "problem", "lm_chat_problem_text")
                        if problem.note:
                            _text(problem.note, "problem", "lm_chat_problem_note")
                        with ui.CollapsableFrame(
                            "Details",
                            name="problem",
                            collapsed=True,
                            height=0,
                            identifier="lm_chat_problem_fold",
                        ):
                            _text(problem.detail, "problem_detail", "lm_chat_problem_detail")
                        self._build_buttons(problem)
                    ui.Spacer(width=_PADDING)
                ui.Spacer(height=_PADDING)

    def _build_buttons(self, problem: Problem) -> None:
        tab, open_settings = problem.fix, self._open_settings
        self._last = row = ui.HStack(height=30, spacing=_GAP)
        with row:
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
