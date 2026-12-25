# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The buttons "Test" and "Find models" of the settings panel (LMCHAT-130). One check at a time.

They are all of the panel that contacts the server of a model, and each one has the host in its text.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from ..providers.base import ChatProvider, ProviderConfig
from ..tools._text import one_line
from ._panel_page import Page
from ._panel_settings import FIRST_MODEL
from .model_check import Found, ServerCheck, check_server, host_of
from .panel_state import Button, Kind, Option, Row, Tone

_LOG = logging.getLogger(__name__)

Wanted = Callable[[], tuple[ProviderConfig, str]]
"""The server and the model on the screen. It raises a ValueError with what is wrong with them."""


class CheckPanel:
    """The check that runs, or the result of the last one."""

    def __init__(
        self, provider_factory: Callable[[ProviderConfig], ChatProvider], on_change: Callable[[], None]
    ) -> None:
        self._provider_factory = provider_factory
        self._on_change = on_change
        self._ending: asyncio.Task[None] | None = None
        self._result: ServerCheck | None = None
        self._models: tuple[str, ...] = ()
        self.task: asyncio.Task[None] | None = None

    def forget(self, *, only_text: bool = False) -> None:
        """What was checked is not on the screen any more. ``only_text``: only the model is another one."""
        self._result = None
        if not only_text:
            self.stop()
            self._models = ()

    def stop(self) -> asyncio.Task[None] | None:
        """Stop the check that runs. Returns the task that still closes its connection, if there is one."""
        if self.task is not None:
            self.task.cancel()
            self._ending, self.task = self.task, None
        return self._ending

    @property
    def options(self) -> tuple[Option, ...]:
        """The models that were found."""
        if not self._models:
            return ()
        return Option("", FIRST_MODEL), *(Option(model, one_line(model)) for model in self._models)

    def find_button(self, page: Page, host: str, wanted: Wanted, *, enabled: bool) -> Button:
        """The button next to the model."""
        start = partial(self._start, wanted, find=True)
        return page.button("check.find", f"Find models on {host}", start, enabled=enabled and not self.task)

    def add_row(self, page: Page, host: str, wanted: Wanted, *, enabled: bool) -> None:
        """The result, and the button to test."""
        text, tone = "Not tested yet.", Tone.PLAIN
        button = page.button("check.test", f"Test {host}", partial(self._start, wanted), enabled=enabled)
        if self.task is not None:
            text = f"Asking {host}..."
            button = page.button("check.stop", "Stop", self.forget)
        elif self._result is not None:
            text = self._result.text
            tone = Tone.GOOD if self._result.found is Found.MODEL else Tone.BAD
        page.add(Row("check", Kind.NOTE, "Connection", text, tone=tone, buttons=(button,)))

    def _start(self, wanted: Wanted, *, find: bool = False) -> None:
        if self.task is None:
            config, model = wanted()
            self._result = None
            self.task = asyncio.ensure_future(self._run(config, model, find, self._ending))

    async def _run(
        self, config: ProviderConfig, model: str, find: bool, ending: asyncio.Task[None] | None
    ) -> None:
        if ending is not None:
            await asyncio.wait([ending])
        try:
            result = await check_server(config, model, provider_factory=self._provider_factory)
        except Exception:
            _LOG.exception("LM Chat could not check the server of the model")
            result = ServerCheck(Found.ERROR, "The check failed. The log says why.")
        if find and result.models:
            count = "1 model" if len(result.models) == 1 else f"{len(result.models)} models"
            result = replace(result, found=Found.MODEL, text=f"{count} on {host_of(config.base_url)}.")
        if self.task is asyncio.current_task():
            self.task, self._result, self._models = None, result, result.models
            self._on_change()
