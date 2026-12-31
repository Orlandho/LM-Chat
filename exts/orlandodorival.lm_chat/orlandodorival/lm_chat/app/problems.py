# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What went wrong, in one plain sentence, and what can be done about it (LMCHAT-133). Kit-free.

A ``Problem`` is what a card of the chat window shows: a turn that failed, no connection, or an MCP server
that did not start. This module makes them, and ``app.chat.ChatController`` says which ones there are now.
Whoever draws them has nothing to decide.

``FIXES`` says which tab of the settings can help for each kind of error of the model's server, and
``FIXES_OF_CONFIG`` for each kind of error of the configuration. ``None``: no setting helps, so the card does
not send the user there.

What a card can hold
    The sentence names the host of the server or the model, and nothing else that the server said. The model
    is in quotes, because without one in the profile its name comes from the server. Of the address it has
    the host and the port only (``model_check.host_of``), because the rest can hold a key. ``detail``
    has the whole text of the error, which can come from the server. The keys and the values of the headers
    that the request had are out of it already (``providers._http``), and those of an MCP server too
    (``tools.mcp``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from http import HTTPStatus
from types import MappingProxyType

from ..agent.earlier_tries import EarlierTries
from ..agent.events import TurnEndReason, TurnFinished
from ..domain.errors import ConfigError, ProviderError, ProviderErrorCause, ProviderErrorKind
from ..domain.events import StreamError
from ..providers.base import is_own_server, was_cut_off
from ..tools._text import one_line, quote_line, reveal_hidden
from ..tools.mcp import McpServerState
from .model_check import host_of, is_about_the_proxy, no_way_text
from .panel_state import Tab
from .settings import NoProfileError, ProviderProfile
from .status import Doubt, ModelMissingError, NoModelsError

__all__ = [
    "END_NOTICES",
    "FIXES",
    "FIXES_OF_CONFIG",
    "OF_THE_ANSWER",
    "ModelServer",
    "Problem",
    "Retry",
    "bug_problem",
    "connection_problem",
    "doubt_text",
    "error_sentence",
    "error_text",
    "mcp_problem",
    "mcp_starting_text",
    "turn_problem",
]

_MAX_NAME = 80
_MAX_NAMED_SERVERS = 5


class Retry(Enum):
    """What "Try again" does."""

    NOTHING = "nothing"
    """There is no such button."""
    MESSAGE = "message"
    """Send the message of the turn that failed again."""
    SERVER = "server"
    """Look for the server of the model again, and then send the message that could not be sent, if any."""
    CONNECTION = "connection"
    """Connect again from the start, which starts the MCP servers too."""


@dataclass(frozen=True, slots=True)
class Problem:
    """What a card shows. ``text`` is one sentence, and ``detail`` goes folded below it.

    ``note`` is what else the user has to know before they try again, or empty. ``fix`` is the tab of the
    settings with what can help, if a setting can. ``about`` is the host of the server, if that is what is
    wrong and not this message: two problems about the same one need one card.
    """

    text: str
    detail: str = field(repr=False)
    fix: Tab | None
    retry: Retry
    note: str = ""
    about: str = field(default="", repr=False, compare=False)

    @property
    def short(self) -> str:
        """``text`` without what to do, and without its end: for the status, which is one line."""
        return self.text.partition(": ")[0].rstrip(".")


@dataclass(frozen=True, slots=True)
class ModelServer:
    """Whom an error is about: the host of a server, and the model there. "" is not known.

    ``is_own``: it is a server of the user or of their network (``providers.base.is_own_server``).
    """

    host: str = ""
    model: str = ""
    has_key: bool = False
    is_own: bool = False

    @classmethod
    def of(cls, profile: ProviderProfile, environ: Mapping[str, str] | None = None) -> ModelServer:
        """The server of ``profile``. Without a name, the model is the first that the server lists."""
        config = profile.resolved_config(environ)
        has_key = bool(config.api_key or config.extra_headers)  # a header can have it too
        return cls(host_of(config.base_url), profile.default_model, has_key, is_own_server(config.base_url))


_KINDS = ProviderErrorKind

FIXES: Mapping[ProviderErrorKind, Tab | None] = MappingProxyType(
    {
        _KINDS.REFUSAL: None,
        _KINDS.OUTPUT_LIMIT: Tab.MODEL,  # the longest answer
        _KINDS.AUTH: Tab.MODEL,
        _KINDS.NOT_FOUND: Tab.MODEL,
        _KINDS.BAD_REQUEST: Tab.MODEL,  # another model, or another temperature
        _KINDS.CONTEXT_LENGTH: Tab.MODEL,  # the context window, or another model
        _KINDS.RATE_LIMIT: None,
        _KINDS.SERVER: None,
        _KINDS.NETWORK: Tab.MODEL,
        _KINDS.TIMEOUT: Tab.MODEL,  # the address, and how long to wait
        _KINDS.PROTOCOL: Tab.MODEL,
        _KINDS.UNKNOWN: Tab.MODEL,  # an address that leads elsewhere, or a key that cannot be sent
    }
)
"""Which tab can help with each kind of error of a model's server. ``_fix`` has the two exceptions."""

FIXES_OF_CONFIG: Mapping[type[ConfigError], Tab | None] = MappingProxyType(
    {
        NoModelsError: Tab.MODEL,
        NoProfileError: Tab.MODEL,
        # A file that is no JSON, or a variable with a wrong value: the panel can change neither.
        ConfigError: None,
    }
)
"""The same for an error of the configuration, before there is a connection."""

# {Host} and {Model} start a sentence.
_SENTENCES: Mapping[ProviderErrorKind, str] = MappingProxyType(
    {
        _KINDS.REFUSAL: "{Model} declined to answer, or a content filter of {host} did.",
        _KINDS.OUTPUT_LIMIT: "{Model} reached the limit for one answer before it said anything.",
        _KINDS.AUTH: "{Host} refused the key.",
        _KINDS.NOT_FOUND: "{Host} did not find {model}: look at its name, and at the address of the server.",
        _KINDS.BAD_REQUEST: "{Host} did not accept the request for {model}.",
        _KINDS.CONTEXT_LENGTH: "This conversation is too long for {model}: a new chat has more room.",
        _KINDS.RATE_LIMIT: "{Host} takes no more requests now: wait a moment, or look at your limits there.",
        _KINDS.SERVER: "{Host} answered with an error of its own.",
        _KINDS.NETWORK: "Nobody answered at {host}: look at the address, and whether the server runs.",
        _KINDS.TIMEOUT: "{Host} did not answer in time.",
        _KINDS.PROTOCOL: "{Host} sent something that is no answer of a model: look at the address.",
        _KINDS.UNKNOWN: "The request to {host} failed.",
    }
)
_NO_KEY = "{Host} wants a key, and there is none."
_NO_MONEY = "{Host} wants a payment before it answers: look there at your credit, and at your spending limit."
_NO_TOOLS = "{Model} cannot use tools at {host}, and LM Chat works with them: choose another model."
_WAIT = "{{Host}} takes no more requests now: wait {wait}, or look at your limits there."
_NOT_ALLOWED = (
    "{Host} does not allow this request for {model}: look there at what your key and your account may use."
)
_CUT_OFF = "The answer of {model} stopped halfway: {host} ended the connection, or sent nothing more."
_REDIRECT = "{Host} sent the request on to another address, so look at the one in the settings."
_NO_MODELS = "{Host} answered, but it has no model: load one there first."
_MODEL_MISSING = "{Host} does not have {model}: choose another one in the settings, or load it there."
_DOUBTS: Mapping[Doubt, str] = MappingProxyType(
    {
        Doubt.NOT_LISTED: "{Host} does not list {model}, so look at its name if no answer comes.",
        Doubt.NO_LIST: "{Host} gives no list of models, so nobody knows yet if {model} works.",
        Doubt.NO_KEY: "LM Chat has no key for {host}, so give it one if no answer comes.",
    }
)
_CAUSES: Mapping[ProviderErrorCause, str] = MappingProxyType(
    {
        ProviderErrorCause.NO_CREDIT: _NO_MONEY,
        ProviderErrorCause.NO_TOOLS: _NO_TOOLS,
        ProviderErrorCause.NOT_ALLOWED: _NOT_ALLOWED,
    }
)
OF_THE_ANSWER = frozenset({_KINDS.REFUSAL, _KINDS.OUTPUT_LIMIT, _KINDS.CONTEXT_LENGTH})
"""The model works: this message, or this chat, is what it could not answer."""

END_NOTICES: Mapping[TurnEndReason, str] = MappingProxyType(
    {
        TurnEndReason.TOOL_BUDGET_EXHAUSTED: "Stopped calling tools: the tool round limit was reached.",
        TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "Stopped calling tools: too many invalid tool calls.",
    }
)
"""What a host shows when a budget ended the turn. In a card, it is the detail."""
_BUDGETS: Mapping[TurnEndReason, str] = MappingProxyType(
    {
        TurnEndReason.TOOL_BUDGET_EXHAUSTED: "{Model} used all the steps that one question can have.",
        TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "{Model} called its tools wrongly too many times.",
    }
)
_BUDGET_NOTE = (
    "It had to answer with what it knew by then, and what it changed stays. The limit is in the settings, "
    "and a new message goes on from here."
)

_CHANGED = (
    "This turn had already {what} before the error: that stays, and if you try again, the AI is told not to "
    "do it twice."
)
_STARTS_AGAIN = "LM Chat starts it again when the AI needs it"
_KEEPS_TRYING = "LM Chat keeps trying by itself."


def turn_problem(end: TurnFinished, server: ModelServer, tries: EarlierTries) -> Problem | None:
    """The card for a turn that ended like ``end``. None if it ended well, or the user stopped it.

    ``tries`` heard this turn, and the earlier ones for the same message.
    A limit is no error: the turn has an answer, and its changes are made. So the same message is not offered
    again, which would ask for those changes once more.
    """
    if end.reason in _BUDGETS:
        text = _filled(_BUDGETS[end.reason], server)
        return Problem(text, END_NOTICES[end.reason], Tab.LIMITS, Retry.NOTHING, _BUDGET_NOTE)
    error = end.error
    if error is None:
        return None
    note, about = _changed_note(tries), "" if error.kind in OF_THE_ANSWER else server.host
    return Problem(_sentence(error, server), error_text(error), _fix(error), Retry.MESSAGE, note, about)


def error_sentence(error: StreamError, server: ModelServer) -> str:
    """What the card for a turn that ended with ``error`` says, for a host without cards."""
    return _sentence(error, server)


def error_text(error: StreamError) -> str:
    """The whole of ``error``: a few words of ours, and those of the server with what is hidden in them."""
    return f"Provider error ({error.kind.value}): {reveal_hidden(error.message)}"


def bug_problem(detail: str, tries: EarlierTries) -> Problem:
    """The card for a turn that a bug of LM Chat ended."""
    return Problem("LM Chat could not finish this turn.", detail, None, Retry.MESSAGE, _changed_note(tries))


def connection_problem(
    error: Exception, detail: str, server: ModelServer, *, keeps_trying: bool = False
) -> Problem:
    """The card for a connection that could not be made, or that is lost. ``detail`` has no secrets."""
    note = _KEEPS_TRYING if keeps_trying else ""
    if isinstance(error, ProviderError):
        return Problem(_sentence(error, server), detail, _fix(error), Retry.SERVER, note, server.host)
    if isinstance(error, ModelMissingError):
        text = _filled(_MODEL_MISSING, server)
    elif isinstance(error, NoModelsError):
        text = _filled(_NO_MODELS, server)
    elif isinstance(error, NoProfileError):
        text = "LM Chat sends nothing, because it cannot use the provider that the settings name."
    elif isinstance(error, ConfigError):
        text = "LM Chat cannot use its settings: the details below say what is wrong, and where."
    else:
        text = "LM Chat could not start its agent."
    fix = next((tab for kind, tab in FIXES_OF_CONFIG.items() if isinstance(error, kind)), None)
    return Problem(text, detail, fix, Retry.SERVER, note, server.host)


def doubt_text(doubt: Doubt, server: ModelServer) -> str:
    """What to say after "Ready", when nobody knows whether the server has the model."""
    return _filled(_DOUBTS[doubt], server)


def mcp_problem(servers: Iterable[McpServerState]) -> Problem | None:
    """The card for the MCP servers that do not run. None if all of them run, or are still starting.

    One that ran has tools, and is started again by the next call of one (``tools.mcp``).
    """
    down = [server for server in servers if not server.runs and not server.starting]
    if not down:
        return None
    names = _names(down)
    if len(down) == 1 and down[0].tools:
        again = "could not be started again, so the AI goes on without its tools"
        text = f"The MCP server {names} stopped, and " + (again if down[0].problem else _STARTS_AGAIN) + "."
    elif len(down) == 1:
        text = f"The MCP server {names} did not start, so the AI goes on without its tools."
    elif any(server.tools for server in down):
        text = f"{len(down)} MCP servers do not run, so the AI goes on without their tools: {names}."
    else:
        text = f"{len(down)} MCP servers did not start, so the AI goes on without their tools: {names}."
    detail = "\n".join(f"{one_line(server.name)}: {server.problem or 'it does not run'}" for server in down)
    return Problem(text, detail, Tab.MCP, Retry.CONNECTION)


def mcp_starting_text(servers: Iterable[McpServerState]) -> str:
    """One line for the MCP servers that are still starting, which is no problem yet. "" if there is none."""
    starting = [server for server in servers if server.starting]
    if not starting:
        return ""
    names = _names(starting)
    if len(starting) == 1:
        text = f"The MCP server {names} is still starting. Once it is ready"
    else:
        text = f"{len(starting)} MCP servers are still starting: {names}. Once one is ready"
    return f"{text}, its tools come with your next message."


def _names(servers: Sequence[McpServerState]) -> str:
    names = [quote_line(server.name, _MAX_NAME) for server in servers[:_MAX_NAMED_SERVERS]]
    if len(servers) > len(names):
        names.append(f"and {len(servers) - len(names)} more")
    return ", ".join(names)


def _sentence(error: ProviderError | StreamError, server: ModelServer) -> str:
    text = _SENTENCES[error.kind]
    wait = error.retry_after_s if isinstance(error, StreamError) else None
    if was_cut_off(error):
        text = _CUT_OFF
    elif error.cause is not None:
        text = _CAUSES[error.cause]
    elif error.kind is ProviderErrorKind.NETWORK:
        if special := no_way_text(error, server.host or "the server of the model"):
            return special
    elif error.kind is ProviderErrorKind.AUTH:
        if error.status == HTTPStatus.FORBIDDEN:
            text = _NOT_ALLOWED
        elif server.host and not server.has_key:
            text = _NO_KEY
    elif error.kind is ProviderErrorKind.UNKNOWN and _is_redirect(error):
        text = _REDIRECT
    elif error.kind is ProviderErrorKind.RATE_LIMIT and wait:
        text = _WAIT.format(wait=_how_long(wait))
    return _filled(text, server)


def _how_long(seconds: float) -> str:
    """``seconds`` in words, rounded up: who comes too early is refused again."""
    for size, name in ((3600, "hour"), (60, "minute")):
        if seconds > 2 * size:
            return f"{math.ceil(seconds / size)} {name}s"
    whole = math.ceil(seconds)
    return f"{whole} second{'' if whole == 1 else 's'}"


def _is_redirect(error: ProviderError | StreamError) -> bool:
    return error.status is not None and error.status < HTTPStatus.BAD_REQUEST


def _filled(text: str, server: ModelServer) -> str:
    name = quote_line(server.model, _MAX_NAME) if server.model else ""  # the server can have chosen it
    return text.format(
        Host=server.host or "The server of the model",
        host=server.host or "the server of the model",
        Model=f"The model {name}".rstrip(),
        model=f"the model {name}".rstrip(),
    )


def _fix(error: ProviderError | StreamError) -> Tab | None:
    if was_cut_off(error) and error.kind is not ProviderErrorKind.TIMEOUT:
        return None
    if error.cause is not None:
        return None if error.cause is ProviderErrorCause.NO_CREDIT else Tab.MODEL
    if error.kind is ProviderErrorKind.NETWORK and is_about_the_proxy(error):
        return None  # a variable of the system names it
    return FIXES[error.kind]


def _changed_note(tries: EarlierTries) -> str:
    if not tries.changes:
        return ""
    what = "changed the stage" if tries.changed_the_stage else "run a tool that can change something"
    return _CHANGED.format(what=what)
