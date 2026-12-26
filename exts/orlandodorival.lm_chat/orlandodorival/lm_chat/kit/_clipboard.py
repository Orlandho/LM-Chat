# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The clipboard of the computer, in Kit (LMCHAT-135). LM Chat only writes into it, after a click on "Copy".

``omni.kit.clipboard`` is an extension of NVIDIA with the same ``copy`` since its first version, in 2022
(https://docs.omniverse.nvidia.com/kit/docs/omni.kit.clipboard/). The Kit SDK 107.3.7 has a copy of it, and
those of 110.4.1 and 110.4.2 do not: there it comes with the app, or from NVIDIA's registry. An app can have
it turned on for a window of its own. In one that has not, the first click on "Copy" turns it on. It is not in
``config/extension.toml``, because LM Chat works without it.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

import omni.kit.app

from ._display import copyable

_LOG = logging.getLogger(__name__)
_EXTENSION = "omni.kit.clipboard"


def copy(text: str) -> bool:
    """Put ``text`` into the clipboard, as ``copyable`` says. False if this app cannot. The log says why."""
    try:
        manager: Any = omni.kit.app.get_app().get_extension_manager()
        if not manager.is_extension_enabled(_EXTENSION):
            manager.set_extension_enabled_immediate(_EXTENSION, True)
        clipboard: Any = importlib.import_module(_EXTENSION)
        clipboard.copy(copyable(text))
    except Exception as error:
        # Only the kind: an error of omni can quote what it was given, and that is the chat.
        _LOG.warning("LM Chat could not use %s (%s)", _EXTENSION, type(error).__name__)
        return False
    return True
