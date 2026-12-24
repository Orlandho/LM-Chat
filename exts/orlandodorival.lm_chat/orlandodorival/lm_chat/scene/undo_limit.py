# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How much memory the undo steps of a stage may take. Without pxr, so any host can import it."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

MAX_UNDO_BYTES = 100 * 1024 * 1024
"""What the undo steps of one stage may hold, in bytes. A step is compressed, and most take under 1 KB."""


def drop_oldest(steps: deque[Any], held: Callable[[], int], limit: int) -> int:
    """Remove the oldest of ``steps`` until they hold at most ``limit`` bytes, but never the newest one.

    Args:
        steps: oldest first. A step holds its checkpoint, and that is what keeps its memory.
        held: how many bytes all the steps hold now (``UsdFileStage.undo_bytes``).
        limit: usually ``MAX_UNDO_BYTES``.

    Returns:
        How many steps were removed.
    """
    dropped = 0
    while len(steps) > 1 and held() > limit:
        steps.popleft()
        dropped += 1
    return dropped
