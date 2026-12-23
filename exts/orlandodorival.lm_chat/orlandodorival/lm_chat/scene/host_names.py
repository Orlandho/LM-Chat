# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tell from its text alone whether a path names another machine.

Imports nothing from pxr, so the tools can use it where usd-core is not installed.
``usd_network`` adds what only the open stage tells.
"""

from __future__ import annotations

import re

# \\host and //host with any mix of slashes, \??\UNC\host, and scheme:// (or scheme:/) for
# any scheme of two letters or more. "file:C:/x" and "file:/C:/x" are local files.
_NAMES_HOST = re.compile(
    r"^\s*(?:[/\\]{2}|[/\\]\?\?[/\\]|(?!file:/?[A-Za-z]:)[A-Za-z][A-Za-z0-9+.\-]+:[/\\])", re.IGNORECASE
)
# The same pattern as in ``list_stage_files``, which runs on its own and cannot share it (a
# test compares them).
_LOCAL_DEVICE = re.compile(
    r"[/\\]{2}[?.][/\\](?P<drive>[A-Za-z]:|Volume\{[^/\\]*\})(?=[/\\])(?!.*[/\\]\.\.(?:[/\\]|$))",
    re.IGNORECASE | re.DOTALL,
)


def names_host(path: str) -> bool:
    r"""Whether ``path`` itself names another machine: a UNC path or any ``scheme://`` path.

    ``\\?\C:\...`` is a local disk.
    """
    return _NAMES_HOST.match(path) is not None and _LOCAL_DEVICE.match(path.lstrip()) is None
