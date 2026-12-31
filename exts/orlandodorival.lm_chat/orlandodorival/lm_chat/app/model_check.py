# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Whether the server of a model answers, for the settings panel (LMCHAT-130). Kit-free.

``app.model_memory`` has what LM Studio can be asked besides.

``check_server`` asks for the list of models and for nothing else, so no message is sent and nothing is
charged. Its answer is one sentence, which tells apart what the user has to do: start the server, correct the
address, the key or the name of the model, or nothing, because some servers work and give no list.

The sentence names the host, never the rest of the address, and nothing that the server said is in it: a
server can quote a part of the key.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..domain.errors import ProviderError, ProviderErrorKind
from ..domain.events import StreamError
from ..providers.base import ChatProvider, ModelInfo, ProviderConfig, is_listed, server_origin
from ..providers.presets import create_provider
from ..tools._text import one_line
from .settings import shown_server
from .status import can_chat, is_no_word_on_the_model, never_got_there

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
    """``text`` is one sentence for the user, and ``models`` the list, if there is one.

    ``in_lm_studio``: the list says that the server is LM Studio.
    """

    found: Found
    text: str
    models: tuple[str, ...] = ()
    in_lm_studio: bool = False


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
        return failed_check(error, host, has_key=bool(config.api_key))
    finally:
        await provider.aclose()
    return _of_the_list(listed, model, host)


def _of_the_list(listed: Sequence[ModelInfo], model: str, host: str) -> ServerCheck:
    models = tuple(entry.id for entry in listed)
    in_lm_studio = any(entry.in_lm_studio for entry in listed)
    if not models:
        return ServerCheck(
            Found.NO_SUCH_MODEL, f"{host} answers, but it lists no models. Load one there first."
        )
    if not model:
        chats = [name for name in models if can_chat(name)]
        if not chats:
            text = f"{host} answers, but it lists no models that can chat. Load one there first."
            return ServerCheck(Found.NO_SUCH_MODEL, text, models, in_lm_studio)
        first = one_line(chats[0])[:_MAX_NAME]
        text = f"Connected to {host}. Without a name, LM Chat uses the first model, {first}."
        return ServerCheck(Found.MODEL, text, models, in_lm_studio)
    if is_listed(listed, model):
        text = f"Connected to {host}, which has the model."
        return ServerCheck(Found.MODEL, text, models, in_lm_studio)
    text = f"{host} answers, but the model is not in its list. Look at the name, or find the models."
    return ServerCheck(Found.NO_SUCH_MODEL, text, models, in_lm_studio)


def failed_check(error: ProviderError, host: str, *, has_key: bool) -> ServerCheck:
    """What ``error``, from the server at ``host``, means for the user."""
    status = "" if error.status is None else f" (HTTP {error.status})"
    if error.kind is ProviderErrorKind.AUTH and error.status != HTTPStatus.FORBIDDEN:
        text = f"{host} refused the key{status}." if has_key else f"{host} wants a key{status}."
        return ServerCheck(Found.KEY_REFUSED, text)
    if error.kind is ProviderErrorKind.TIMEOUT and error.status is None:
        return ServerCheck(Found.NO_ANSWER, f"{host} did not answer in time.")
    if error.kind is ProviderErrorKind.NETWORK:
        silent = f"Nobody answers at {host}. Look at the address, and whether the server runs."
        return ServerCheck(Found.NO_ANSWER, no_way_text(error, host) or silent)
    if is_no_word_on_the_model(error):
        text = f"{host} answers, but gives no list of models{status}, so nobody knows yet if the model works."
        return ServerCheck(Found.NO_LIST, text)
    if never_got_there(error):
        return ServerCheck(Found.ERROR, f"{host} could not be asked. Look at the address and at the key.")
    return ServerCheck(Found.ERROR, f"{host} answers with an error{status}. Try again later.")


def is_about_the_proxy(error: ProviderError | StreamError) -> bool:
    """Whether a NETWORK ``error`` comes from the proxy that the environment names, or from its address.

    Its text then has the variable, such as HTTPS_PROXY (``providers._proxy``). A host is in small letters
    there, and many a server of models has "proxy" in its name.
    """
    return error.status is not None or "_PROXY" in error.message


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
