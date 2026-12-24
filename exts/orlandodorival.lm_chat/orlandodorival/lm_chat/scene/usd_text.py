# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Whether USD can read back the text that it writes for a layer.

It cannot when a path expression holds one of these (usd-core 24.05 to 26.11):

- a name with a letter such as ñ;
- a relative path in a prim that a variant holds: USD writes the variant in the path, ``/World{v=one}M``.

The file that the user wrote can be fine: ``"Lamp"`` in a prim named ``Señal`` can be read, but USD
keeps it, and writes it, as ``"/World/Señal/Lamp"``.
"""

from __future__ import annotations

import re

from pxr import Sdf

from .session_argument import error_text

# What the expressions above have on their line. The samples of an animated one are on other lines.
_SUSPECT = re.compile(r"pathExpression[^\n]*(?:[{\x80-\U0010ffff]|\.timeSamples)")


def unreadable(text: str, *, quick: bool = False) -> str | None:
    """Why USD cannot read ``text``, which it wrote for a layer itself; None when it can.

    Reading a big layer takes seconds, so text without a path expression is not read. With ``quick``,
    neither is text whose expressions have nothing that is known to fail: for what runs at each edit,
    not for what decides whether a file is replaced.
    """
    if not (_SUSPECT.search(text) if quick else "pathExpression" in text):
        return None
    try:
        if Sdf.Layer.CreateAnonymous(".usda").ImportFromString(text):
            return None
    except Exception as error:
        return (error_text(error).strip().splitlines() or [type(error).__name__])[0]
    return "USD gives no reason"
