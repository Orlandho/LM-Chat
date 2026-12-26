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
- The stack has a limit since ``omni.kit.commands`` 1.6.0 (Kit 110.4): the setting
  ``/exts/omni.kit.commands/maxUndoStackSize``, 10000 by default. A full stack drops its
  oldest entries, so its length says nothing about what was recorded. This module looks at
  which entry is on top instead. A group with more entries than the limit is dropped too, and
  cannot be rolled back.

Only this module imports ``omni.kit.undo``. In a Kit version without it, the extension still
starts and reads the scene, and refuses every edit with ``SceneUnsupportedError``.

Owner: work piece (b), scene. Also used by ``kit.python_executor``.
"""

from __future__ import annotations

import logging
from collections.abc import MutableSequence, Sequence
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any, cast

from ..domain.errors import SceneUnsupportedError

_LOGGER = logging.getLogger(__name__)

_USED = (
    "begin_group",
    "end_group",
    "get_redo_stack",
    "get_undo_stack",
    "subscribe_on_change",
    "undo",
    "unsubscribe_on_change",
)
_NO_UNDO = (
    "this version of Omniverse Kit has no undo groups that LM Chat can use (omni.kit.undo), so an edit "
    "could not be undone. LM Chat can read the scene here, but not change it"
)


def _find_kit_undo() -> Any:  # noqa: ANN401 - omni has no stubs
    """The module ``omni.kit.undo``, or None when this Kit version lacks something of it that is used here."""
    try:
        import omni.kit.undo  # noqa: PLC0415 - may be missing
    except ImportError:
        return None
    module = cast("object", omni.kit.undo)
    return module if all(hasattr(module, name) for name in _USED) else None


kit_undo = _find_kit_undo()


def last_undo_entry() -> object:
    """The newest entry of Kit's undo stack, None when it is empty. Every recorded command adds one.

    Raises:
        SceneUnsupportedError: this Kit version has no undo stack.
    """
    if kit_undo is None:
        raise SceneUnsupportedError(_NO_UNDO)
    stack = cast("Sequence[object]", kit_undo.get_undo_stack())
    return stack[-1] if stack else None


def undo_entries() -> tuple[object, ...]:
    """The entries of Kit's undo stack, the oldest first. Empty in a Kit version without one."""
    return () if kit_undo is None else tuple(cast("Sequence[object]", kit_undo.get_undo_stack()))


def atomic_undo_group() -> AbstractContextManager[None]:
    """Return a context manager that records its body as one undo step.

    If the body raises, every command executed inside is undone, then the exception
    propagates. Synchronous only: the body must not ``await``.
    """
    return AtomicUndoGroup()


class AtomicUndoGroup(AbstractContextManager[None]):
    """The context manager behind ``atomic_undo_group``; single use.

    After the body raised, ``rolled_back`` tells whether every command recorded inside was
    undone and the undo stack ends where it did before the group. It is None while no
    rollback has run.

    Raises (on enter):
        SceneUnsupportedError: this Kit version has no undo stack.
        RuntimeError: another undo group is already open, or the group was reused.
    """

    def __init__(self) -> None:
        self.rolled_back: bool | None = None
        self._last_before: object = None
        self._group_entry: object = None

    def __enter__(self) -> None:
        if self._group_entry is not None:
            raise RuntimeError("an AtomicUndoGroup can be entered only once")
        last_before = last_undo_entry()
        kit_undo.begin_group()
        group_entry = last_undo_entry()
        if group_entry is last_before:  # Kit records only the outermost group
            kit_undo.end_group()
            raise RuntimeError("atomic_undo_group cannot run inside another open undo group")
        self._last_before = last_before
        self._group_entry = group_entry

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
            kit_undo.end_group()
        except Exception:
            if exc_type is None:
                raise
            _LOGGER.exception("closing a failed undo group raised")
        if exc_type is not None:
            self.rolled_back = self._roll_back()

    def _roll_back(self) -> bool:
        entries = list(cast("Sequence[object]", kit_undo.get_undo_stack()))
        if self._group_entry not in entries:
            _LOGGER.error("cannot roll back: the undo group is no longer on the undo stack")
            return False
        # undo() pops the group entry and every entry after it. When the undo() of an entry
        # raises, Kit logs it and skips that entry (or stops there, since omni.kit.commands
        # 1.6.1), so count the entries it reports as undone: only then is the stage known to be
        # back where it was.
        expected = len(entries) - entries.index(self._group_entry)
        reports: list[list[object]] = []

        def collect(names: Sequence[object]) -> None:
            reports.append(list(names))

        kit_undo.subscribe_on_change(collect)
        try:
            result = cast("object", kit_undo.undo())
        except Exception:
            _LOGGER.exception("undo of a failed undo group raised")
            return False
        finally:
            kit_undo.unsubscribe_on_change(collect)
        undone = bool(result) and bool(reports) and len(reports[-1]) == expected
        if not undone:
            _LOGGER.error("the rollback of a failed undo group did not undo every command")
        redo_stack = cast("MutableSequence[object]", kit_undo.get_redo_stack())
        if redo_stack and redo_stack[-1] is self._group_entry:
            redo_stack.pop()
        # A full stack may have dropped the entries before the group, all of them if it was long.
        last = last_undo_entry()
        return undone and (last is None or last is self._last_before)
