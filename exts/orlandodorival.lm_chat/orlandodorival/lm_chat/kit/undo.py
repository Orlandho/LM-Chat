# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""All-or-nothing undo grouping over ``omni.kit.undo``.

How it uses ``omni.kit.undo`` (Kit SDK ``exts/omni.kit.commands/omni/kit/undo/undo.py``):

- ``begin_group()`` pushes one level-0 "Group" entry on the undo stack when no group is
  open. Commands executed until ``end_group()`` are recorded as level-1 entries after
  it, so one ``undo()`` reverts all of them.
- On failure the group is closed and ``undo()`` reverts it. The group entry that
  ``undo()`` moves to the redo stack is then dropped, so Redo cannot replay a batch
  that failed half-way.
- Rolling back a group nested in another open group would need ``undo()`` to revert
  the outer group as well, so nesting is refused.

Owner: work piece (b), scene. Also used by ``kit.python_executor``.
"""

from __future__ import annotations

import logging
from collections.abc import MutableSequence, Sequence
from contextlib import AbstractContextManager
from types import TracebackType
from typing import cast

import omni.kit.undo

_LOGGER = logging.getLogger(__name__)


def atomic_undo_group() -> AbstractContextManager[None]:
    """Return a context manager that records its body as one undo step.

    If the body raises, every command executed inside is undone, then the exception
    propagates. Synchronous only: the body must not ``await``.
    """
    return AtomicUndoGroup()


class AtomicUndoGroup(AbstractContextManager[None]):
    """The context manager behind ``atomic_undo_group``; single use.

    After the body raised, ``rolled_back`` tells whether the undo stack is back to its
    length before the group, which means every command recorded inside was undone.
    It is None while no rollback has run.

    Raises (on enter):
        RuntimeError: another undo group is already open, or the group was reused.
    """

    def __init__(self) -> None:
        self.rolled_back: bool | None = None
        self._depth_before: int | None = None
        self._group_entry: object = None

    def __enter__(self) -> None:
        if self._depth_before is not None:
            raise RuntimeError("an AtomicUndoGroup can be entered only once")
        stack = cast("Sequence[object]", omni.kit.undo.get_undo_stack())
        depth_before = len(stack)
        omni.kit.undo.begin_group()
        if len(stack) != depth_before + 1:
            omni.kit.undo.end_group()
            raise RuntimeError("atomic_undo_group cannot run inside another open undo group")
        self._depth_before = depth_before
        self._group_entry = stack[-1]

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # end_group() closes the group (decrements Kit's group count) before anything in
        # it can raise, so no group stays open. If it raises while the body already
        # failed, keep the body's exception and still try the rollback.
        try:
            omni.kit.undo.end_group()
        except Exception:
            if exc_type is None:
                raise
            _LOGGER.exception("closing a failed undo group raised")
        if exc_type is not None:
            self.rolled_back = self._roll_back()

    def _roll_back(self) -> bool:
        stack = cast("Sequence[object]", omni.kit.undo.get_undo_stack())
        if self._group_entry not in stack:
            _LOGGER.error("cannot roll back: the undo group is no longer on the undo stack")
            return False
        # undo() pops the group entry and every entry after it. Kit's Undo command logs
        # and skips an entry whose undo() raises, so count the entries it reports as
        # undone: only then is the stage known to be back where it was.
        expected = len(stack) - list(stack).index(self._group_entry)
        reports: list[list[object]] = []

        def collect(names: Sequence[object]) -> None:
            reports.append(list(names))

        omni.kit.undo.subscribe_on_change(collect)
        try:
            result = cast("object", omni.kit.undo.undo())
        except Exception:
            _LOGGER.exception("undo of a failed undo group raised")
            return False
        finally:
            omni.kit.undo.unsubscribe_on_change(collect)
        undone = bool(result) and bool(reports) and len(reports[-1]) == expected
        if not undone:
            _LOGGER.error("the rollback of a failed undo group did not undo every command")
        redo_stack = cast("MutableSequence[object]", omni.kit.undo.get_redo_stack())
        if redo_stack and redo_stack[-1] is self._group_entry:
            redo_stack.pop()
        return undone and len(stack) == self._depth_before
