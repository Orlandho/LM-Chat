# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``CodeExecutor`` that runs approved code in the Kit process.

Not a sandbox: the code has every right the Kit process has. Globals hold ``omni``
and ``stage``; the code imports anything else itself. Owner: work piece (c), agent
and tools.
"""

from __future__ import annotations

import omni.usd

from ..tools.run_python import CodeExecutor, ExecutionOutcome


class KitPythonExecutor(CodeExecutor):
    """Runs code on the main thread inside ``kit.undo.atomic_undo_group``."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context = omni.usd.get_context(usd_context_name)

    def execute(self, code: str) -> ExecutionOutcome:
        """See ``CodeExecutor.execute``."""
        raise NotImplementedError("work piece (c)")
