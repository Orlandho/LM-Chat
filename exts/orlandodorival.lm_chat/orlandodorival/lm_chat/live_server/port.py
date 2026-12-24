# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the server needs from its host, and what the host is told about a call."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

from ..domain.errors import LMChatError
from ..domain.tools import ToolSpec
from ..domain.values import JsonObject


class LiveServerError(LMChatError):
    """The server cannot start. The message is for the user."""


class CallEndedError(LMChatError):
    """The other AI does not wait for this call any more, so the call must change nothing."""


class Ending(Enum):
    """Why a call ended before it started to act."""

    TIME = auto()
    CANCELLED = auto()
    """The client sent a cancellation."""
    HUNG_UP = auto()
    """The client closed the connection."""
    STOPPED = auto()
    """The server was closed."""


class Clock(Protocol):
    """The time that calls are measured with."""

    def time(self) -> float:
        """Seconds that only go up."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait."""
        ...


class LoopClock:
    """The time of the running asyncio loop."""

    def time(self) -> float:
        """``loop.time()``."""
        return asyncio.get_running_loop().time()

    async def sleep(self, seconds: float) -> None:
        """``asyncio.sleep``."""
        await asyncio.sleep(seconds)


@dataclass(frozen=True, slots=True)
class LiveClient:
    """The name and version that a client gives itself: one line each, cut, hidden characters escaped.

    Only to show to the user. Any client can use any name, so no permission can depend on it.
    """

    name: str
    version: str


class LiveCall:
    """One call of another AI.

    ``id`` is unique from the start of the server to its close. ``arguments`` is as the client sent it:
    any JSON object, not checked against the schema of the tool. ``deadline`` is in the time of the
    server's clock (``loop.time()``, unless the host gave another).
    """

    def __init__(
        self,
        call_id: str,
        client: LiveClient,
        tool: ToolSpec,
        arguments: JsonObject,
        *,
        deadline: float,
        clock: Clock,
        has_hung_up: Callable[[], bool],
    ) -> None:
        self.id = call_id
        self.client = client
        self.tool = tool
        self.arguments = arguments
        self.deadline = deadline
        self._clock = clock
        self._has_hung_up = has_hung_up
        self._started = False
        self._ending: Ending | None = None
        self._ended = asyncio.Event()

    @property
    def ending(self) -> Ending | None:
        """Why the call ended before it started, or None."""
        return self._ending

    @property
    def started(self) -> bool:
        """Whether ``start`` let the call act."""
        return self._started

    def start(self) -> None:
        """Ask to act on the stage. The host calls it after the approval, right before the change.

        From then on the client gets the real result, however long it takes, because the change cannot
        be taken back. So nothing should be awaited between this and the end of the change.

        Raises:
            CallEndedError: the time is over, or the client does not wait any more. Change nothing.
        """
        if self._clock.time() >= self.deadline:
            self.end(Ending.TIME)
        elif self._has_hung_up():  # asked now: the loop can need a few frames to tell of it
            self.end(Ending.HUNG_UP)
        if self._ending is not None:
            raise CallEndedError(f"the call of {self.tool.name} ended before it could start")
        self._started = True

    def end(self, ending: Ending) -> bool:
        """End the call, for the server. False, and nothing happens, if it had started or ended."""
        if self._started or self._ending is not None:
            return False
        self._ending = ending
        self._ended.set()
        return True

    async def wait_ended(self) -> None:
        """Return once ``end`` has ended the call."""
        await self._ended.wait()


@dataclass(frozen=True, slots=True)
class CallDone:
    """The tool ran. ``text`` is what it returned, and ``data`` the same as JSON, if there is any.

    Neither is wrapped or cut: the server does both.
    """

    text: str
    data: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class CallRefused:
    """The tool did not run. ``reason`` is for the other AI and must quote nothing from the stage."""

    reason: str


class LiveStage(Protocol):
    """The tools of the open stage, for another AI. The host implements it."""

    def tools(self) -> Sequence[ToolSpec]:
        """The tools offered now. The server leaves out ``run_python`` and every EXTERNAL tool."""
        ...

    async def call(self, call: LiveCall) -> CallDone | CallRefused:
        """Run ``call``, or say why not. It runs as a task of its own, on the server's loop.

        The host asks the user before a change, and refuses it when there is nobody to ask. What the
        user allowed in the chat does not count here. Right before a WRITE tool acts, the host calls
        ``call.start()``, and lets its error pass.

        The user can open another stage while the question waits. The server cannot see that, so the host
        remembers which stage it asks about and refuses the call when another one is open at the end
        (``SceneGateway.stage_key``, as the agent does), after its last ``await`` and before ``call.start()``.

        The task is cancelled when the call ends without having started: any open question to the user
        must then go away. Several calls can wait at the same time.

        Raises:
            ToolError, SceneError: the tool failed. The message goes to the other AI, as untrusted data.
            CallEndedError: from ``call.start()``.
        """
        ...
