# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``StageFiles`` over a Kit ``UsdContext`` (LMCHAT-153).

These are the methods that the menu File ends in (``omni.kit.window.file``), in the form that does not wait.
They return whether it worked, and write to the log what went wrong.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, cast

import omni.usd

from ..domain.errors import ToolExecutionError
from ..tools.app_ports import OpenFile, StageFiles


class KitStageFiles(StageFiles):
    """The stage of the ``UsdContext`` ``usd_context_name``."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context: Any = omni.usd.get_context(usd_context_name)  # omni has no stubs

    def open_file(self) -> OpenFile | None:
        """See ``StageFiles.open_file``."""
        if cast("object", self._context.get_stage()) is None:
            return None
        path = "" if self._context.is_new_stage() else str(self._context.get_stage_url())
        return OpenFile(path, bool(self._context.has_pending_edit()))

    def exists(self, path: str) -> bool:
        """See ``StageFiles.exists``."""
        return os.path.lexists(path)

    def new(self) -> None:
        """See ``StageFiles.new``."""
        _do("open an empty scene", self._context.new_stage)

    def open(self, path: str) -> None:
        """See ``StageFiles.open``."""
        _do(f"open {path}", lambda: self._context.open_stage(path))

    def save(self) -> None:
        """See ``StageFiles.save``."""
        self._save("save the scene", self._context.save_stage)

    def save_as(self, path: str) -> None:
        """See ``StageFiles.save_as``."""
        self._save(f"save the scene as {path}", lambda: self._context.save_as_stage(path))

    def _save(self, what: str, work: Callable[[], object]) -> None:
        if not self._context.can_save_stage():
            raise ToolExecutionError(f"Omniverse cannot {what} now: it is busy with the scene")
        _do(what, work)


def _do(what: str, work: Callable[[], object]) -> None:
    try:
        worked = work()
    except Exception as error:
        raise ToolExecutionError(f"Omniverse could not {what}: {type(error).__name__}: {error}") from error
    if worked is False:  # the documents of Kit do not say what new_stage returns
        raise ToolExecutionError(f"Omniverse could not {what}. Its log says why")
