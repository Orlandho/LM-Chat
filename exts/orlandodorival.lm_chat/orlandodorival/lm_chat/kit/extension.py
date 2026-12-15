# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Single ``IExt`` of LM-Chat v2 and composition root.

Owner: work piece (d), kit and UI.
"""

from __future__ import annotations

import omni.ext


class LMChatExtension(omni.ext.IExt):
    """Builds the object graph on startup and tears it down on shutdown.

    Startup order: settings, provider, scene gateway, tools (scene, run_python, MCP),
    approval gate, agent loop, window. Shutdown closes the window, cancels the running
    turn, then awaits ``McpHub.aclose`` and ``ChatProvider.aclose``.
    """

    def on_startup(self, ext_id: str) -> None:
        """Compose and show the chat window."""
        raise NotImplementedError("work piece (d)")

    def on_shutdown(self) -> None:
        """Release every resource created in ``on_startup``."""
        raise NotImplementedError("work piece (d)")
