# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Text for omni.ui widgets. No Kit import, so pytest covers it."""

from __future__ import annotations

import re

_SURROGATE = re.compile("[\ud800-\udfff]")


def displayable(text: str) -> str:
    r"""``text`` as omni.ui accepts it; every widget that shows outside text needs this.

    omni.ui converts strings to UTF-8 and raises ``TypeError`` for a lone surrogate (half
    of a UTF-16 pair), which models, MCP servers and saved chats can hold. The two halves
    of a pair, as two streamed deltas can bring them, become their character; a lone one
    is shown as its ``\uXXXX`` escape. Other text is returned unchanged.
    """
    if not _SURROGATE.search(text):
        return text
    joined = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return _SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", joined)
