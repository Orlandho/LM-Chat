# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Whether the server of a model answers, for the settings panel (LMCHAT-130). Kit-free.

``check_server`` asks for the list of models and for nothing else, so no message is sent and nothing is
charged. Its answer is one sentence, which tells apart what the user has to do: start the server, correct the
address, the key or the name of the model, or nothing, because some servers work and give no list.

The sentence names the host, never the rest of the address, and nothing that the server said is in it: a
server can quote a part of the key.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from ..domain.errors import ProviderError, ProviderErrorKind
from ..domain.events import StreamError
from ..providers.base import ChatProvider, ProviderConfig, server_origin
from ..providers.presets import create_provider
from ..tools._text import one_line
from .settings import shown_server
from .status import has_no_list

CHECK_TIMEOUT_S = 15.0
"""For the whole question. A local server that is busy with an answer, or loads a model, can take a while."""

_MAX_NAME = 80


class Found(StrEnum):
    """What became of a check."""

    MODEL = "model"
    """The server answers, and has the model. Or none is chosen, and it has some."""
    NO_ANSWER = "no answer"
    KEY_REFUSED = "key refused"
    NO_SUCH_MODEL = "no such model"
    NO_LIST = "no list"
    """The server answers, but gives no list of models. It may still work."""
    ERROR = "error"
    """The server answers with an error of its own."""


@dataclass(frozen=True, slots=True)
class ServerCheck:
    """``text`` is one sentence for the user, and ``models`` the list, if there is one."""

    found: Found
    text: str
    models: tuple[str, ...] = ()


def host_of(url: str) -> str:
    """The host and the port of ``url``, to show. Nothing else of it: the rest can hold a key."""
    return shown_server(server_origin(url)).partition("://")[2] or "this address"


async def check_server(
    config: ProviderConfig,
    model: str,
    *,
    provider_factory: Callable[[ProviderConfig], ChatProvider] = create_provider,
    timeout_s: float = CHECK_TIMEOUT_S,
) -> ServerCheck:
    """Ask the server of ``config`` for its models, and whether ``model`` is one of them; "" is any.

    It raises nothing for a server that is down, and can be cancelled. The connection is closed at the end.
    """
    host = host_of(config.base_url)
    provider = provider_factory(config)
    try:
        async with asyncio.timeout(timeout_s):
            listed = await provider.list_models()
    except TimeoutError:
        return ServerCheck(Found.NO_ANSWER, f"{host} did not answer in {timeout_s:g} seconds.")
    except ProviderError as error:
        return _failed(error, host, has_key=bool(config.api_key))
    finally:
        await provider.aclose()
    models = tuple(entry.id for entry in listed)
    if not models:
        return ServerCheck(
            Found.NO_SUCH_MODEL, f"{host} answers, but it lists no models. Load one there first."
        )
    if not model:
        first = one_line(models[0])[:_MAX_NAME]
        text = f"Connected to {host}. Without a name, LM Chat uses the first model, {first}."
        return ServerCheck(Found.MODEL, text, models)
    if model in models or f"{model}:latest" in models:  # Ollama adds that tag to a name without one
        return ServerCheck(Found.MODEL, f"Connected to {host}, which has the model.", models)
    text = f"{host} answers, but the model is not in its list. Look at the name, or find the models."
    return ServerCheck(Found.NO_SUCH_MODEL, text, models)


def _failed(error: ProviderError, host: str, *, has_key: bool) -> ServerCheck:
    status = "" if error.status is None else f" (HTTP {error.status})"
    if error.kind is ProviderErrorKind.AUTH:
        text = f"{host} refused the key{status}." if has_key else f"{host} wants a key{status}."
        return ServerCheck(Found.KEY_REFUSED, text)
    if error.kind is ProviderErrorKind.TIMEOUT and error.status is None:
        return ServerCheck(Found.NO_ANSWER, f"{host} did not answer in time.")
    if error.kind is ProviderErrorKind.NETWORK:
        silent = f"Nobody answers at {host}. Look at the address, and whether the server runs."
        return ServerCheck(Found.NO_ANSWER, no_way_text(error, host) or silent)
    if has_no_list(error) and not _never_got_there(error):
        text = f"{host} answers, but gives no list of models{status}, so nobody knows yet if the model works."
        return ServerCheck(Found.NO_LIST, text)
    if _never_got_there(error):
        return ServerCheck(Found.ERROR, f"{host} could not be asked. Look at the address and at the key.")
    return ServerCheck(Found.ERROR, f"{host} answers with an error{status}. Try again later.")


def _never_got_there(error: ProviderError) -> bool:
    """An error of this side, such as a key that no header can have."""
    return error.kind is ProviderErrorKind.UNKNOWN and error.status is None


def is_about_the_proxy(error: ProviderError | StreamError) -> bool:
    """Whether a NETWORK ``error`` comes from the proxy that the environment names, or from its address."""
    return error.status is not None or "PROXY" in error.message.upper()


def no_way_text(error: ProviderError | StreamError, host: str) -> str:
    """What is in the way to ``host``, for a NETWORK ``error``; "" if nobody answers there.

    The adapter says it in its own words, which quote no server (``providers._http``).
    """
    if is_about_the_proxy(error):
        return f"There is no way to {host}: {error.message.rstrip('.')}."
    if "Certificate" in error.message or "SSL" in error.message:
        return (
            f"There is no secure connection with {host}. Look at http:// or https:// in the address, and at "
            "the certificate of the server."
        )
    return ""
