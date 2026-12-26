# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the user does while a scene plays, for its logic: the keys and the clicks (LMCHAT-143).

The host says it for each step (``PlayInputs``). ``Rehearsal`` does it in place of the user, so that a model
sees what a key or a click changes when nobody is there to press it.

No pxr and no omni imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlayInputs:
    """One step: the keys that are down (``domain.scene.REACTION_KEYS``), and the paths just clicked."""

    held: frozenset[str] = frozenset()
    clicked: tuple[str, ...] = ()


NOTHING = PlayInputs()


@dataclass(frozen=True, slots=True)
class Awaited:
    """Something that the logic of a scene waits for: a key, or a click on the object at a path."""

    name: str
    is_key: bool

    def __str__(self) -> str:
        return f"the key {self.name}" if self.is_key else f"a click on {self.name}"


class Rehearsal:
    """Does, one after another, all that the logic of a scene waits for, and then once more.

    So what one press changes and the next one puts back shows, as well as what moves while a key is held.
    Never two at once: the keys for left and right would cancel each other.
    """

    _ROUNDS = (0.1, 0.55)  # when each one starts, as a part of the seconds that the scene plays
    _SHARE = 0.4  # of the seconds, for each round
    _HELD_S = 0.5  # at most

    def __init__(self, seconds: float) -> None:
        self._starts = tuple(part * seconds for part in self._ROUNDS)
        self._room = self._SHARE * seconds
        self._round = 0
        self._next = 0  # in this round
        self._held: Awaited | None = None
        self._until = 0.0
        self._done: dict[Awaited, list[float]] = {}

    def at(self, time: float, awaited: Sequence[Awaited]) -> PlayInputs:
        """What the user would do ``time`` seconds after the start. Call it for each step.

        ``awaited`` can only grow: a program says what it waits for when it runs.
        """
        if self._held is not None:
            held = self._held
            if time < self._until:
                return PlayInputs(frozenset({held.name})) if held.is_key else NOTHING
            self._held = None
            return NOTHING  # one step in which nothing is pressed
        due = sum(time >= start for start in self._starts)
        if due != self._round:
            self._round, self._next = due, 0
        if not due or self._next >= len(awaited):
            return NOTHING
        self._held, self._next = awaited[self._next], self._next + 1
        self._until = time + min(self._HELD_S, self._room / len(awaited))
        self._done.setdefault(self._held, []).append(time)
        if self._held.is_key:
            return PlayInputs(frozenset({self._held.name}))
        return PlayInputs(clicked=(self._held.name,))

    def described(self) -> tuple[str, ...]:
        """What it did, a line for each key and object."""
        return tuple(
            f"{one}, at {' and at '.join(f'{time:.2g} s' for time in times)}"
            for one, times in self._done.items()
        )
