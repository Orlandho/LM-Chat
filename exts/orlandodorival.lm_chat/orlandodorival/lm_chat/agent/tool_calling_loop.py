# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Default ``AgentLoop``: provider rounds with tool calling.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from ..domain.messages import Message
from ..providers.base import ChatProvider
from ..scene.gateway import SceneGateway
from ..tools.base import Tool
from .approval import ApprovalGate
from .events import AgentEvent
from .loop import AgentLoop, AgentSettings


class ToolCallingAgentLoop(AgentLoop):
    """Implements the ``AgentLoop.run_turn`` contract.

    ``scene`` may be None (no stage open): the snapshot is then omitted.
    """

    def __init__(
        self,
        provider: ChatProvider,
        tools: Sequence[Tool],
        approval: ApprovalGate,
        scene: SceneGateway | None,
        settings: AgentSettings,
    ) -> None:
        self._provider = provider
        self._tools = tuple(tools)
        self._approval = approval
        self._scene = scene
        self._settings = settings

    def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        """See ``AgentLoop.run_turn``."""
        raise NotImplementedError("work piece (c)")
