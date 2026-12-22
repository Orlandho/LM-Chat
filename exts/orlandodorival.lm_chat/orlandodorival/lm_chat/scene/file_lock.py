# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Wait a moment for a file that another program has open. Standard library only."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

_RETRY_DELAYS_S = (0.005, 0.01, 0.02)

_T = TypeVar("_T")


def retry_while_locked(action: Callable[[], _T]) -> _T:
    """Run ``action``; on ``PermissionError`` try again a few times, about 35 ms in all.

    On Windows a file that another process (a second Kit app, a virus scanner) has open
    for a moment cannot be replaced, read or deleted: WinError 5 or 32. The waits are
    this short because the callers run on Kit's main thread.

    Raises:
        PermissionError: the file was still locked at the last attempt.
    """
    for delay in _RETRY_DELAYS_S:
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()
