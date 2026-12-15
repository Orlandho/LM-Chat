# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""All-or-nothing undo grouping over ``omni.kit.undo``.

Owner: work piece (b), scene. Also used by ``kit.python_executor``.
"""

from __future__ import annotations

from contextlib import AbstractContextManager


def atomic_undo_group() -> AbstractContextManager[None]:
    """Return a context manager that records its body as one undo step.

    If the body raises, every command executed inside is undone, then the exception
    propagates. Synchronous only: the body must not ``await``.
    """
    raise NotImplementedError("work piece (b)")
