# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The private file format argument ``usd_file`` adds to a layer identifier.

It is an implementation detail, so it is removed from text for the user or the model.
Imports nothing from pxr, so the CLI can use it before a stage is open.
"""

from __future__ import annotations

import re

SESSION_ARGUMENT = "lmchat_session"
_IN_TEXT = re.compile(rf":SDF_FORMAT_ARGS:{SESSION_ARGUMENT}=[0-9a-f]+")


def without_session_argument(text: str) -> str:
    """``text`` with each layer identifier that has the argument reduced to its path."""
    return _IN_TEXT.sub("", text)
