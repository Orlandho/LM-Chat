# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The keys and the clicks of the user while a scene plays, for its logic (LMCHAT-143). No omni imports.

``playback.py`` gives it Kit's keyboard and selection.

- A key counts while it is down, whatever part of Omniverse has it, but not while the user writes in the
  window of LM Chat.
- A click in the viewport selects what is under it, so a prim that is selected anew was clicked. If the scene
  waits for a click on it, it is unselected again: else a second click on it would change nothing. So is one
  that was selected before Play, such as a button that the user has just made.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Protocol

from ..domain.scene import REACTION_KEYS
from ..scene.play_inputs import NOTHING, Awaited, PlayInputs

_LOG = logging.getLogger(__name__)


class Keyboard(Protocol):
    """The keyboard of the app."""

    def is_down(self, key: str) -> bool:
        """Whether one of ``REACTION_KEYS`` is held down."""
        ...

    def is_writing(self) -> bool:
        """Whether what the user types goes to a text."""
        ...


class Selection(Protocol):
    """The selected prims of the open stage."""

    def paths(self) -> Sequence[str]:
        """The paths of the selected prims."""
        ...

    def clear(self) -> None:
        """Select nothing."""
        ...


class UserInput:
    """What the user does, from one frame to the next. An error of Kit ends it, and the log says so once."""

    def __init__(self, keyboard: Callable[[], Keyboard], selection: Callable[[], Selection]) -> None:
        self._make = keyboard, selection
        self._made: tuple[Keyboard, Selection] | None = None
        self._broken = False
        self._selected: tuple[str, ...] = ()

    def begin(self) -> None:
        """A scene starts to play: what is selected now was not clicked for it."""
        self._selected = ()
        self._guarded(self._note_selection)

    def now(self, awaited: Sequence[Awaited]) -> PlayInputs:
        """What the user does in this frame, of what the scene waits for."""
        if not awaited:
            return NOTHING
        return self._guarded(lambda parts: self._look(parts, awaited)) or NOTHING

    def _note_selection(self, parts: tuple[Keyboard, Selection]) -> PlayInputs:
        self._selected = tuple(parts[1].paths())
        return NOTHING

    def _look(self, parts: tuple[Keyboard, Selection], awaited: Sequence[Awaited]) -> PlayInputs:
        keyboard, selection = parts
        keys = [one.name for one in awaited if one.is_key and one.name in REACTION_KEYS]
        held = [] if not keys or keyboard.is_writing() else [key for key in keys if keyboard.is_down(key)]
        before, self._selected = self._selected, tuple(selection.paths())
        clicked = tuple(path for path in self._selected if path not in before)
        objects = [one.name for one in awaited if not one.is_key]
        if any(path == name or path.startswith(f"{name}/") for path in self._selected for name in objects):
            selection.clear()
            self._selected = ()
        return PlayInputs(frozenset(held), clicked)

    def _guarded(self, look: Callable[[tuple[Keyboard, Selection]], PlayInputs]) -> PlayInputs | None:
        if self._broken:
            return None
        try:
            if self._made is None:
                self._made = self._make[0](), self._make[1]()
            return look(self._made)
        except Exception:
            self._broken = True
            _LOG.warning("LM Chat: the scenes hear no keys and no clicks in this Kit", exc_info=True)
            return None
