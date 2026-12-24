# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the server needs from its host, and what the host is told about a call."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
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
        """Seconds that only go up. It can be asked from a click too, when no loop runs (``SystemClock``)."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait."""
        ...


class SystemClock(Clock):
    """``time.monotonic``, which asyncio's own loops measure with too.

    It does not ask the loop on purpose. In Omniverse the code of a button runs on the thread of the loop, but
    between two of its steps: no loop is running then, and ``asyncio.get_running_loop`` raises.
    """

    def time(self) -> float:
        """See ``Clock.time``."""
        return time.monotonic()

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
    """One call of another AI, as the host sees it.

    ``id`` is unique from the start of the server to its close. ``arguments`` is as the client sent it:
    any JSON object, not checked against the schema of the tool. ``deadline`` is in the time of the
    server's clock (``SystemClock``, unless the host gave another).

    The host cannot start or end a call: that is in ``calls.ServedCall``, for the server only.
    """

    def __init__(
        self, call_id: str, client: LiveClient, tool: ToolSpec, arguments: JsonObject, *, deadline: float
    ) -> None:
        self.id = call_id
        self.client = client
        self.tool = tool
        self.arguments = arguments
        self.deadline = deadline
        self._ending: Ending | None = None

    @property
    def ending(self) -> Ending | None:
        """Why the call ended before it started, or None."""
        return self._ending


@dataclass(frozen=True, slots=True)
class CallDone:
    """The tool ran. ``text`` is what it returned, and ``data`` the same as JSON, if there is any.

    Neither is wrapped or cut: the server does both.
    """

    text: str
    data: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class CallRefused:
    """The tool did not run, or failed in a way that only the log tells.

    ``reason`` is for the other AI and must quote nothing from the stage.
    """

    reason: str


class PreparedCall(Protocol):
    """A call that may run: the user approved it, or it only reads."""

    async def run(self) -> CallDone | CallRefused:
        """Run the tool. Only the server calls this, once.

        For a change it does so right after the call started, which cannot happen once the client was told
        that nothing changed. So the change comes before the first ``await``.

        Raises:
            ToolError, SceneError: the tool failed. The message goes to the other AI, as untrusted data.
        """
        ...

    def too_late(self) -> None:
        """The server does not run this change, because the call has ended. Comes in place of ``run``."""


class LiveStage(Protocol):
    """The tools of the open stage, for another AI. The host implements it.

    A call has two steps, so that no host can forget the end of the time or a client that went away.
    ``prepare`` asks the user and changes nothing. What it returns is run by the server, which asks first
    whether the call still counts, with nothing in between (``calls.CallRunner``).
    """

    def tools(self) -> Sequence[ToolSpec]:
        """The tools offered now. The server leaves out ``run_python`` and every EXTERNAL tool."""
        ...

    def heard_from(self, client: LiveClient) -> None:
        """A client with the token sent a request. Only to tell the user who is there."""
        ...

    async def prepare(self, call: LiveCall) -> PreparedCall | CallRefused:
        """Check ``call`` and ask the user about a change. It runs as a task of its own, on the server's loop.

        The host refuses a change when there is nobody to ask. What the user allowed in the chat does not
        count here.

        The user can open another stage while the question waits. The server cannot see that, so the host
        remembers which stage it asks about, and refuses in ``PreparedCall.run`` when another one is open
        (``SceneGateway.stage_key``, as the agent does).

        The task is cancelled when the call ends without having started: any open question to the user
        must then go away, and ``LiveCall.ending`` says why. Several calls can wait at the same time.

        Raises:
            ToolError, SceneError: as ``PreparedCall.run``.
        """
        ...
