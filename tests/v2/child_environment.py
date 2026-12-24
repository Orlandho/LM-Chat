# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The variables that a Python process adds to its own environment as it starts.

The tests of what an MCP server inherits ask a real server for the names of its variables. Some of
those names never came from the client. In the C locale, which is what a process without ``LANG``
gets, Python sets ``LC_CTYPE`` (PEP 538), and macOS adds ``__CF_USER_TEXT_ENCODING``. CPython's own
test of an empty environment leaves them out too (``test_empty_env`` in ``test_subprocess.py``).
"""

from __future__ import annotations

import os
import subprocess
import sys


def names_added_by_the_child() -> set[str]:
    """The names that a new Python process has and its parent did not pass, on this machine.

    Measured on a process that gets ``LANG`` or nothing, so it cannot hide a variable that the
    client leaks. With a ``LANG`` that works, Python does not add ``LC_CTYPE``, and neither do we.
    """
    if sys.platform == "win32":  # it adds none, and Python does not start there without SYSTEMROOT
        return set()
    passed = {name: os.environ[name] for name in ("LANG",) if name in os.environ}
    listed = subprocess.run(
        [sys.executable, "-I", "-c", "import os; print(*os.environ, sep='\\n')"],
        env=passed,
        capture_output=True,
        text=True,
        check=True,
    )
    return set(listed.stdout.split()) - passed.keys()
