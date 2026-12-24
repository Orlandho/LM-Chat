# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Paths that a user typed, which may start with ``~``. Standard library only.

A process can have no home folder: a container often runs as a user id that the system does
not know, with no ``HOME``. ``Path.expanduser`` then raises ``RuntimeError``, which no caller
expects. Only a path that starts with ``~`` needs a home folder.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


def expand_user(path: str | os.PathLike[str], error: Callable[[str], Exception]) -> Path:
    """``path`` with a leading ``~`` or ``~user`` replaced by that home folder.

    ``error`` makes the exception from a message, so that each caller raises the type its
    own callers handle.

    Raises:
        Exception: what ``error`` returns, when the home folder is not known.
    """
    try:
        return Path(path).expanduser()
    except RuntimeError:
        text = f"no home folder is known for {Path(path).parts[0]!r} in {str(path)!r}; write the full path"
        raise error(text) from None
