# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings panel asks the server of a model (LMCHAT-130, LMCHAT-135). One question at a time.

Nothing is sent before a click on one of these, and each one has the host in its text, or in the question that
comes before it:

- "Test" and "Find models" ask for the list of models. If that list says that the server is LM Studio, they
  ask it too what it has in its memory. No other server gets that second question.
- "See what is loaded" asks only that. It is there before a test too if the address is the usual one of
  LM Studio.
- "Free memory" takes one model out of the memory of LM Studio, after a second click: another program can be
  using it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from ..providers.base import ChatProvider, ProviderConfig
from ..providers.lm_studio import LoadedModel
from ..tools._text import one_line
from ._panel_page import Asked, Page
from ._panel_settings import FIRST_MODEL
from .model_check import Found, ServerCheck, check_server, host_of
from .model_memory import Memory, free_memory, look_at_memory, quoted_name
from .panel_state import Button, Kind, Option, Row, Tone

_LOG = logging.getLogger(__name__)

_FAILED = "The check failed. The log says why."
_MAX_LOADED = 8  # rows: LM Studio has one or two, as a rule

Wanted = Callable[[], tuple[ProviderConfig, str]]
"""The server and the model on the screen. It raises a ValueError with what is wrong with them."""


class CheckPanel:
    """The question that runs, or the result of the last ones."""

    def __init__(
        self, provider_factory: Callable[[ProviderConfig], ChatProvider], on_change: Callable[[], None]
    ) -> None:
        self._provider_factory = provider_factory
        self._on_change = on_change
        self._ending: asyncio.Task[None] | None = None
        self._result: ServerCheck | None = None
        self._models: tuple[str, ...] = ()
        self._in_lm_studio = False
        self._memory: Memory | None = None
        self._about_memory = False  # the question that runs
        self.task: asyncio.Task[None] | None = None

    def forget(self, *, only_text: bool = False) -> None:
        """What was checked is not on the screen any more. ``only_text``: only the model is another one."""
        self._result = None
        if not only_text:
            self.stop()
            self._models = ()
            self._in_lm_studio = False

    def stop(self) -> asyncio.Task[None] | None:
        """Stop the check that runs. Returns the task that still closes its connection, if there is one.

        What is in the memory is forgotten too: the next message can change it.
        """
        self._memory = None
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
        free = enabled and self.task is None
        button = page.button("check.test", f"Test {host}", partial(self._start, wanted), enabled=free)
        if self.task is not None and not self._about_memory:
            text = f"Asking {host}..."
            button = page.button("check.stop", "Stop", self.forget)
        elif self._result is not None:
            text = self._result.text
            tone = Tone.GOOD if self._result.found is Found.MODEL else Tone.BAD
        page.add(Row("check", Kind.NOTE, "Connection", text, tone=tone, buttons=(button,)))

    def add_memory(
        self, page: Page, host: str, wanted: Wanted, ask: Callable[[Asked], None], *, is_usual: bool
    ) -> None:
        """What LM Studio has in its memory. No row if nobody knows that the server is LM Studio.

        ``is_usual``: it is at the address where LM Studio usually is, so the user can ask. ``ask`` puts a
        second click below its row.
        """
        memory, label = self._memory, "Memory of LM Studio"
        if self.task is not None and self._about_memory:
            stop = page.button("memory.stop", "Stop", self._stop_asking)
            page.add(Row("memory", Kind.NOTE, label, f"Asking {host}...", buttons=(stop,)))
            return
        if not (is_usual or self._in_lm_studio):
            return
        text, tone = "Not asked yet.", Tone.PLAIN
        if memory is not None:
            text = memory.text
            tone = Tone.GOOD if memory.freed else Tone.PLAIN if memory.is_known else Tone.BAD
        look = partial(self._start_memory, wanted)
        button = page.button("memory.look", f"See what is loaded on {host}", look, enabled=self.task is None)
        page.add(Row("memory", Kind.NOTE, label, text, tone=tone, buttons=(button,)))
        for model in () if memory is None else memory.models[:_MAX_LOADED]:
            self._add_loaded(page, host, wanted, ask, model)

    def _add_loaded(
        self, page: Page, host: str, wanted: Wanted, ask: Callable[[Asked], None], model: LoadedModel
    ) -> None:
        key = f"memory:{model.id}"
        risk = (
            f"Another program could be using {quoted_name(model)} on {host}, or an answer that is being "
            "written now. LM Studio loads it again when a message needs it, which can take a while."
        )
        free = partial(self._start_memory, wanted, model)
        asked = partial(ask, Asked(key, risk, "Free it", free))
        length = model.context_length
        text = "Loaded." if length is None else f"Loaded, with a context window of {length} tokens."
        button = page.button(f"memory.free:{model.id}", "Free memory", asked, enabled=self.task is None)
        page.add(Row(key, Kind.ITEM, one_line(model.id), text, buttons=(button,)))

    def _stop_asking(self) -> None:
        self.stop()

    def _start(self, wanted: Wanted, *, find: bool = False) -> None:
        if self.task is None:
            config, model = wanted()
            self._result = self._memory = None
            self._about_memory = False
            self.task = asyncio.ensure_future(self._run(config, model, find, self._ending))

    def _start_memory(self, wanted: Wanted, model: LoadedModel | None = None) -> None:
        """Look at the memory, or take ``model`` out of it first."""
        if self.task is None:
            config, _model = wanted()
            self._memory = None
            self._about_memory = True
            self.task = asyncio.ensure_future(self._run_memory(config, model, self._ending))

    async def _run_memory(
        self, config: ProviderConfig, model: LoadedModel | None, ending: asyncio.Task[None] | None
    ) -> None:
        if ending is not None:
            await asyncio.wait([ending])
        try:
            memory = await (look_at_memory(config) if model is None else free_memory(config, model))
        except Exception:
            _LOG.exception("LM Chat could not ask LM Studio about its memory")
            memory = Memory((), _FAILED, is_known=False)
        if self.task is asyncio.current_task():
            self.task, self._memory = None, memory
            self._on_change()

    async def _run(
        self, config: ProviderConfig, model: str, find: bool, ending: asyncio.Task[None] | None
    ) -> None:
        if ending is not None:
            await asyncio.wait([ending])
        memory: Memory | None = None
        try:
            result = await check_server(config, model, provider_factory=self._provider_factory)
            if result.in_lm_studio:
                memory = await look_at_memory(config)
        except Exception:
            _LOG.exception("LM Chat could not check the server of the model")
            result = ServerCheck(Found.ERROR, _FAILED)
        if find and result.models:
            count = "1 model" if len(result.models) == 1 else f"{len(result.models)} models"
            result = replace(result, found=Found.MODEL, text=f"{count} on {host_of(config.base_url)}.")
        if self.task is asyncio.current_task():
            self.task, self._result, self._models = None, result, result.models
            self._in_lm_studio, self._memory = result.in_lm_studio, memory
            self._on_change()
