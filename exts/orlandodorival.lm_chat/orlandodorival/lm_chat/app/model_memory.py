# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What LM Studio has in its memory, and to free it, for the settings panel (LMCHAT-135). Kit-free.

A model takes much of the memory of the graphics card, which the scene needs too. LM Studio loads it again by
itself when a message needs it, unless the user turned that off there.

Only a click of the user may call these functions (``app._panel_check``), never a tool or a text of a model:
another program can be using the same LM Studio. Each answer is about the server of the ``config`` that they
get, and nothing that the server said is in a text, except the names of its models.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

from ..domain.errors import ProviderError
from ..providers.base import ProviderConfig
from ..providers.lm_studio import LmStudio, LoadedModel
from ..tools._text import quote_line
from .model_check import CHECK_TIMEOUT_S, Found, failed_check, host_of

_MAX_NAME = 80


@dataclass(frozen=True, slots=True)
class Memory:
    """What is in the memory now, and ``text``, for the user. ``is_known`` False: ``text`` says why not."""

    models: tuple[LoadedModel, ...]
    text: str
    is_known: bool = True
    freed: bool = False


def quoted_name(model: LoadedModel) -> str:
    """The name of ``model`` inside a sentence: the server said it, so it is in quotes and on one line."""
    return quote_line(model.id, _MAX_NAME)


async def look_at_memory(config: ProviderConfig, *, timeout_s: float = CHECK_TIMEOUT_S) -> Memory:
    """Ask the LM Studio of ``config`` what it has loaded. Raises nothing for a server that is down."""
    studio = LmStudio(config)
    try:
        return await _look(studio, config, timeout_s)
    finally:
        await studio.aclose()


async def free_memory(
    config: ProviderConfig, model: LoadedModel, *, timeout_s: float = CHECK_TIMEOUT_S
) -> Memory:
    """Have the LM Studio of ``config`` take ``model`` out of its memory, and look at what is there then."""
    studio = LmStudio(config)
    problem: str | None = None
    try:
        try:
            async with asyncio.timeout(timeout_s):
                await studio.unload(model.id)
        except TimeoutError:
            problem = f"it did not answer in {timeout_s:g} seconds"
        except ProviderError as error:
            status = "" if error.status is None else f" (HTTP {error.status})"
            problem = f"it answered with an error{status}"
        now = await _look(studio, config, timeout_s)
    finally:
        await studio.aclose()
    # The list decides, if there is one: the model can also have gone by itself just before.
    is_there = any(other.id == model.id for other in now.models)
    if is_there if now.is_known else problem is not None:
        why = problem or "it says that it did, and still lists it"
        text = f"{host_of(config.base_url)} did not take {quoted_name(model)} out of its memory: {why}."
        return replace(now, text=text)
    text = f"{quoted_name(model)} is out of the memory. LM Studio loads it again when a message needs it."
    return replace(now, text=text, freed=True)


async def _look(studio: LmStudio, config: ProviderConfig, timeout_s: float) -> Memory:
    host = host_of(config.base_url)
    try:
        async with asyncio.timeout(timeout_s):
            models = await studio.loaded_models()
    except TimeoutError:
        return Memory((), f"{host} did not answer in {timeout_s:g} seconds.", is_known=False)
    except ProviderError as error:
        failed = failed_check(error, host, has_key=bool(config.api_key))
        older = f"{host} does not say what is in its memory: that needs LM Studio 0.4.0 or later."
        return Memory((), older if failed.found is Found.NO_LIST else failed.text, is_known=False)
    count = {0: "No model is", 1: "1 model is"}.get(len(models), f"{len(models)} models are")
    return Memory(models, f"{count} in the memory of {host}.")
