# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Whether USD can read back the text that it writes for a layer.

It cannot when a path expression holds a path with a letter such as ñ (usd-core 24.05 to 26.11).
Such an expression is not only the work of code: ``"./Lamp"`` in a prim named ``Señal`` can be read,
but USD keeps it, and writes it, as ``"/World/Señal/Lamp"``.
"""

from __future__ import annotations

from pxr import Sdf

from .session_argument import error_text


def unreadable(text: str) -> str | None:
    """Why USD cannot read ``text``, which it wrote for a layer itself; None when it can.

    Only text with both a path expression and a letter outside ASCII is read: a big layer takes seconds.
    """
    if text.isascii() or "pathExpression" not in text:
        return None
    try:
        if Sdf.Layer.CreateAnonymous(".usda").ImportFromString(text):
            return None
    except Exception as error:
        return (error_text(error).strip().splitlines() or [type(error).__name__])[0]
    return "USD gives no reason"
