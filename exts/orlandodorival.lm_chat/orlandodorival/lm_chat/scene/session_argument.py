# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The private file format argument ``usd_file`` adds to a layer identifier, and USD's errors as text.

The argument is an implementation detail, so it is removed from text for the user or the model.
Imports nothing from pxr, so the CLI can use it before a stage is open.
"""

from __future__ import annotations

import re

SESSION_ARGUMENT = "lmchat_session"
_IN_TEXT = re.compile(rf":SDF_FORMAT_ARGS:{SESSION_ARGUMENT}=[0-9a-f]+")


def without_session_argument(text: str) -> str:
    """``text`` with each layer identifier that has the argument reduced to its path."""
    return _IN_TEXT.sub("", text)


def error_text(error: Exception) -> str:
    """``str(error)`` without the argument, also when that raises.

    USD 26.11 can cut its message in the middle of a letter such as ñ, which is not valid UTF-8.
    """
    try:
        text = str(error)
    except UnicodeDecodeError as cut:
        text = cut.object.decode("utf-8", "replace")
    return without_session_argument(text)


def first_line(error: Exception) -> str:
    """The first line of ``error_text``, or the name of the type when there is no text."""
    text = error_text(error).strip()
    return text.splitlines()[0] if text else type(error).__name__
