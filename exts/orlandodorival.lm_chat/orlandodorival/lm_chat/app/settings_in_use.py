# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a program that is open does when its settings change (LMCHAT-126). Kit-free.

The window, the command line and the MCP server for a file share one settings file, so a change in one of
them has to reach the others while they run. Two promises meet there:

- a change of the user holds everywhere;
- nothing that a running agent does reaches its own permissions (``docs/SECURITY_MODEL.md``). Python code, or
  an MCP server with a tool that writes files, could write the settings file.

So what a program does with a change depends on the field (``FELT``):

- **What allows less counts at once,** from the next message: ``stage_changes`` to something stricter, Python
  off, an MCP server that is off, gone or changed. What the user takes away in that window with a click counts
  also if a turn that still ran wrote it into the file again.
- **What allows more waits,** until the program starts again or the user clicks in that same window. The user
  is told once. A program that lost a permission does not get it back from the file either.
- **The rest counts from the next message:** the profile, its address, model and key, and the limits. The user
  is told which model is used and where, before anything is sent there.

``compare`` decides that, and is pure. ``SettingsInUse`` keeps the settings of one program: its host calls
``look`` before each message, and never while a turn runs, so a turn ends with the settings that it began
with. In a window, a click that asks or refuses more counts in it all the same (``app.connection``).
``look`` costs one read of two small files, and nothing happens between two messages. The host loads
its settings with a function that puts the environment and the command line over the file, so what they say
stays above the file all the time.

A file that cannot be read at that moment, or is not valid JSON because somebody is editing it, changes
nothing: the program goes on with what it had, says so once, and looks again before the next message. With no
file the settings are the built-in ones, as at the start.

A file that can be read may still have a value that LM Chat does not understand, and leaves out. The log says
it. Whoever works in a window does not read the log, so the window says it too, once (LMCHAT-167).

The MCP server for a file has the same rule in ``settings_file.FileServerInUse``, because it must not import
this module.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..agent.approval import STAGE_CHANGES_NOTES, ApprovalRule, StageChanges
from ..domain.errors import ConfigError
from ..providers.base import server_origin
from ..tools._text import one_line, quote_line
from ..tools.mcp import McpServerConfig
from ._files import UNREADABLE, CorruptFileError
from .environment import load_settings
from .settings import (
    KEYS_FILE,
    ActivityLog,
    AppSettings,
    KeySource,
    ProviderProfile,
    SettingsEdit,
    SettingsLoad,
    SettingsStore,
    shown_server,
)
from .settings_file import problems

__all__ = ["FELT", "Click", "Comparison", "Felt", "SettingsChange", "SettingsInUse", "Waiting", "compare"]

_LOG = logging.getLogger(__name__)

_MAX_NAME_CHARS = 80
_MAX_MISREAD = 3
_MAX_MISREAD_CHARS = 300
_MAX_NAMED_SERVERS = 5
_WHEN = "when you open LM Chat again"
_HOW = "To use it in this window now, press the gear."


class Felt(Enum):
    """When a program that is open uses a change of a field of ``AppSettings``."""

    PERMISSION = "permission"
    """What allows less: from the next message. What allows more: after a new start, or a click."""
    NEXT_MESSAGE = "next message"
    START_OR_CLICK = "start or click"
    """Any change waits. It says what the log keeps of what the agent does, so a file must not turn it off."""
    START = "start"
    """Any change waits for the next start, also with a click: only the start of the program can use it."""
    ELSEWHERE = "elsewhere"
    """Another part of LM Chat, or another program, reads it by itself. Nothing here uses it."""


FELT: Mapping[str, Felt] = MappingProxyType(
    {
        "profiles": Felt.NEXT_MESSAGE,
        "active_profile": Felt.NEXT_MESSAGE,
        "budgets": Felt.NEXT_MESSAGE,
        "mcp_start_timeout_s": Felt.NEXT_MESSAGE,
        "mcp_servers": Felt.PERMISSION,
        "use_mcp_servers": Felt.PERMISSION,
        "stage_changes": Felt.PERMISSION,
        "approval_without_window": Felt.PERMISSION,
        "allow_python": Felt.PERMISSION,
        "activity_log": Felt.START_OR_CLICK,
        "activity_detail": Felt.START_OR_CLICK,
        "save_history": Felt.START,
        "live_server": Felt.ELSEWHERE,  # its switch in the window (``app.live``)
        "file_server": Felt.ELSEWHERE,  # the MCP server for a file (``settings_file.FileServerInUse``)
        "skipped_mcp_servers": Felt.ELSEWHERE,  # what ``load`` could not use
        "skipped_profiles": Felt.ELSEWHERE,  # the same, and why the active profile cannot be used
    }
)
"""Every field of ``AppSettings``. One that is missing here never changes in a program that is open."""


@dataclass(frozen=True, slots=True)
class Waiting:
    """Something that the settings say, and this program does not use yet.

    ``field`` is the name in ``AppSettings``, and ``value`` exactly what waits: for ``mcp_servers``, one
    server. ``text`` is one sentence for the user, with what to do. ``with_click`` False: a click does not
    help either. ``in_use`` is what this program does meanwhile, if it is a choice between more than two.
    """

    field: str
    value: StageChanges | ApprovalRule | ActivityLog | McpServerConfig | bool | None
    text: str
    with_click: bool = True
    in_use: StageChanges | ApprovalRule | None = dataclasses.field(default=None, compare=False)

    @property
    def key(self) -> tuple[str, object]:
        """Tells it from any other, whatever its text."""
        return self.field, self.value

    def used_in(self, settings: AppSettings) -> AppSettings:
        """``settings`` with it."""
        if isinstance(self.value, McpServerConfig):
            servers = (*_running(settings), self.value)
            return replace(settings, use_mcp_servers=True, mcp_servers=servers)
        change: dict[str, Any] = {self.field: self.value}
        return replace(settings, **change)


@dataclass(frozen=True, slots=True)
class Click:
    """What the user did in the settings of this window, since the settings in use."""

    given: tuple[Waiting, ...]
    """What it allows."""
    written: AppSettings | None = None
    """The settings of the file after it, if it wrote them. A permission that they do not have is gone, also
    if a turn that still ran put it into the file again."""


@dataclass(frozen=True, slots=True)
class Comparison:
    """What a program that uses some settings does with others. See ``compare``."""

    settings: AppSettings
    """What it uses from the next message."""
    waiting: tuple[Waiting, ...] = ()
    lost: tuple[str, ...] = ()
    """One sentence for each thing that is not allowed any more."""
    news: str = ""
    """What else is new, in one notice. It names the model, its profile and its server if one of them is."""
    problem: str = ""
    """Why something of the new settings is not used, that is neither of the above."""
    reconnect: bool = False
    """Another connection is needed: the model, the MCP servers or whether there is Python changed."""


def compare(
    in_use: AppSettings,
    now: AppSettings,
    clicks: Iterable[Click] = (),
    *,
    asks: bool = True,
    environ: Mapping[str, str] | None = None,
) -> Comparison:
    """What a program that uses ``in_use`` does when its settings say ``now``.

    What a click of ``clicks`` allows counts as far as the later ones and ``now`` say it too.
    ``asks``: there is somebody to ask, so ``stage_changes`` decides; else ``approval_without_window`` does.
    The other one is not looked at. ``environ`` has the keys (``ProviderProfile.resolved_config``).
    """
    parts = (
        (_stage_changes, _python, _servers) if asks else (_rule, _servers)
    )  # with nobody to ask, no Python
    allowed = in_use
    for click in clicks:
        for item in click.given:
            allowed = item.used_in(allowed)
        if (written := click.written) is not None:
            for part in parts:
                allowed = part(in_use, allowed, written, [], [])
    follows: dict[str, Any] = {
        name: getattr(now, name) for name, felt in FELT.items() if felt in (Felt.NEXT_MESSAGE, Felt.ELSEWHERE)
    }
    settings, problem = _with_the_keys_of(in_use, replace(allowed, **follows))
    waiting: list[Waiting] = []
    lost: list[str] = []
    for part in parts:
        settings = part(in_use, settings, now, waiting, lost)
    for name in _WAITS_ALWAYS:
        value: ActivityLog | bool | None = getattr(now, name)
        if value != getattr(settings, name):
            text = f"{name} is different in the settings now; it counts {_WHEN}."
            waiting.append(Waiting(name, value, text, with_click=FELT[name] is Felt.START_OR_CLICK))
    return Comparison(
        settings,
        tuple(waiting),
        tuple(lost),
        _news(in_use, settings, environ),
        problem,
        reconnect=_connection(in_use, environ) != _connection(settings, environ),
    )


_WAITS_ALWAYS = tuple(name for name, felt in FELT.items() if felt in (Felt.START_OR_CLICK, Felt.START))


# --- permissions: each function gives ``settings`` with less of one, or as it was -------------


def _stage_changes(
    in_use: AppSettings, settings: AppSettings, now: AppSettings, waiting: list[Waiting], lost: list[str]
) -> AppSettings:
    rule = now.stage_changes
    if rule.allows_more_than(settings.stage_changes):
        waiting.append(_more("stage_changes", rule, settings.stage_changes))
        return settings
    if in_use.stage_changes.allows_more_than(rule):
        lost.append(
            STAGE_CHANGES_NOTES.get(rule)
            or "LM Chat asks about each stage change again (stage_changes in the settings file)."
        )
    return replace(settings, stage_changes=rule)


def _rule(
    in_use: AppSettings, settings: AppSettings, now: AppSettings, waiting: list[Waiting], lost: list[str]
) -> AppSettings:
    rule, more = now.approval_without_window, ApprovalRule.APPROVE_WRITES
    if rule is more and settings.approval_without_window is not more:
        waiting.append(_more("approval_without_window", rule, settings.approval_without_window))
        return settings
    if rule is not more and in_use.approval_without_window is more:
        lost.append("Every change is refused now (approval_without_window in the settings file).")
    return replace(settings, approval_without_window=rule)


def _more(name: str, rule: StageChanges | ApprovalRule, in_use: StageChanges | ApprovalRule) -> Waiting:
    text = f'{name} is "{rule.value}" in the settings now, which allows more; it counts {_WHEN}.'
    return Waiting(name, rule, text, in_use=in_use)


def _python(
    in_use: AppSettings, settings: AppSettings, now: AppSettings, waiting: list[Waiting], lost: list[str]
) -> AppSettings:
    if now.allow_python and not settings.allow_python:
        text = f"Python code is on in the settings now; the model can use it {_WHEN}."
        waiting.append(Waiting("allow_python", True, text))
        return settings
    if in_use.allow_python and not now.allow_python:
        lost.append("Python code is off now, as the settings file says.")
    return replace(settings, allow_python=now.allow_python)


def _running(settings: AppSettings) -> tuple[McpServerConfig, ...]:
    """The MCP servers that LM Chat starts with ``settings``."""
    if not settings.use_mcp_servers:
        return ()
    return tuple(server for server in settings.mcp_servers if server.enabled)


def _servers(
    in_use: AppSettings, settings: AppSettings, now: AppSettings, waiting: list[Waiting], lost: list[str]
) -> AppSettings:
    """All of a server counts, and not only its name: with another command it is another program.

    So one that changed is stopped, because the settings do not have it any more, and the new one waits.
    """
    allowed, wanted = _running(settings), _running(now)
    lost.extend(
        f"MCP server {_name(server.name)} is stopped: it is off, gone or changed in the settings."
        for server in _running(in_use)
        if server not in wanted
    )
    waiting.extend(
        Waiting(
            "mcp_servers",
            server,
            f"MCP server {_name(server.name)} is new in the settings, or changed; it starts {_WHEN}.",
        )
        for server in dict.fromkeys(wanted)
        if server not in allowed
    )
    kept = tuple(server for server in allowed if server in wanted)
    return replace(settings, use_mcp_servers=now.use_mcp_servers, mcp_servers=kept)


# --- the model and the limits --------------------------------------------------------

_LIMITS_OF_A_PROFILE: dict[str, Any] = {
    "context_window": None,
    "temperature": None,
    "max_output_tokens": None,
}
"""What a profile has without them. They need no other connection. Any other field of a profile does."""


def _connection(
    settings: AppSettings, environ: Mapping[str, str] | None
) -> tuple[ProviderProfile | None, bool, tuple[McpServerConfig, ...]]:
    """What a connection is made of (``app.compose``). Another one is needed if this is different."""
    return _model(settings, environ), settings.allow_python, _running(settings)


def _model(settings: AppSettings, environ: Mapping[str, str] | None) -> ProviderProfile | None:
    """The active profile without its limits, and with only the key that is sent, wherever it comes from.

    None if it cannot be used, as in the file before the click that corrects it.
    """
    if not settings.has_profile:
        return None
    profile = settings.profile()
    config = profile.resolved_config(environ)
    return replace(profile, config=config, api_key_env=(), saved_key=None, **_LIMITS_OF_A_PROFILE)


def _news(old: AppSettings, new: AppSettings, environ: Mapping[str, str] | None) -> str:
    if not (old.has_profile and new.has_profile):
        return ""
    before, after = old.profile(), new.profile()
    texts: list[str] = []
    if _model(old, environ) != _model(new, environ):
        model = f"the model {_name(after.default_model)}" if after.default_model else "the first model"
        key = after.key_status(environ)
        source = "No key is sent" if key.source is KeySource.NONE else f"Key: {key.text}"
        # Only the server: the rest of the address can hold a key.
        server = shown_server(server_origin(after.config.base_url)) or "an address that is not valid"
        texts.append(f"LM Chat now uses {model} of the profile {_name(after.name)}, at {server}. {source}.")
    same_profile = before.name == after.name
    if (old.budgets, old.mcp_start_timeout_s) != (new.budgets, new.mcp_start_timeout_s) or (
        same_profile and any(getattr(before, name) != getattr(after, name) for name in _LIMITS_OF_A_PROFILE)
    ):
        texts.append("The new limits count from now on.")
    return one_line(f"The settings changed. {' '.join(texts)}") if texts else ""


def _name(name: str) -> str:
    """``name`` of the settings file in quotes, on one line: any program can have written it."""
    return quote_line(name, _MAX_NAME_CHARS)


def _with_the_keys_of(in_use: AppSettings, now: AppSettings) -> tuple[AppSettings, str]:
    """``now`` with the saved keys of ``in_use`` in the place of those that cannot be read, and what to say.

    A saved key is only for its own server (``SavedKey``), so it does not follow another address.
    """
    old = {profile.name: profile.saved_key for profile in in_use.profiles}
    profiles: list[ProviderProfile] = []
    problem = ""
    for profile in now.profiles:
        key, had = profile.saved_key, old.get(profile.name)
        if key is not None and not key.key and had is not None and had.key:
            if profile.name == now.active_profile:
                problem = f"{KEYS_FILE} cannot be used now, so LM Chat goes on with the key that it had."
            profiles.append(replace(profile, saved_key=had))
        else:
            profiles.append(profile)
    return replace(now, profiles=tuple(profiles)), problem


# --- one program ------------------------------------------------------------------------


def _texts(items: list[Waiting]) -> list[str]:
    """What to tell about ``items``: one sentence each, and one for all the MCP servers."""
    servers = [_name(item.value.name) for item in items if isinstance(item.value, McpServerConfig)]
    if len(servers) <= 1:
        return [item.text for item in items]
    names = ", ".join(servers[:_MAX_NAMED_SERVERS])
    if len(servers) > _MAX_NAMED_SERVERS:
        names += f" and {len(servers) - _MAX_NAMED_SERVERS} more"
    others = [item.text for item in items if not isinstance(item.value, McpServerConfig)]
    return [*others, f"MCP servers {names} are new in the settings, or changed; they start {_WHEN}."]


def _misread_text(found: Sequence[str]) -> str:
    """What a window says about the warnings ``found``. They can quote the file, so each one is one line."""
    lines = [one_line(text.removeprefix("settings: ")) for text in found[:_MAX_MISREAD]]
    lines = [line if len(line) <= _MAX_MISREAD_CHARS else f"{line[:_MAX_MISREAD_CHARS]}..." for line in lines]
    if len(found) == 1:
        return f"Something in the settings is not right: {lines[0]}."
    if len(found) > len(lines):
        lines.append(f"{len(found) - len(lines)} more, in the log")
    return "\n- ".join([f"{len(found)} things in the settings are not right:", *lines])


@dataclass(frozen=True, slots=True)
class SettingsChange:
    """What an open program does before it sends a message. ``SettingsInUse.settings`` has what it uses."""

    notices: tuple[str, ...] = ()
    """What to tell the user, before anything is sent."""
    changed: bool = False
    """``settings`` is different. Without ``reconnect``, only limits and approvals are, and nothing has to be
    closed or started for them (``app.compose.Services.with_settings``)."""
    reconnect: bool = False
    """Another connection has to be made with ``settings``, before the message is sent."""


class SettingsInUse:
    """The settings of one open program, from its start on. The module docstring has the rules.

    ``path`` is the settings file that the host was given, None for the usual one. ``load`` gives the settings
    of the host, with everything that goes over the file, and raises ConfigError; by default it is
    ``app.environment.load_settings``. ``asks`` and ``environ``: see ``compare``. ``has_gear``: the program is
    a window with the settings panel, so its user can be sent there to use what waits.
    """

    def __init__(
        self,
        path: Path | None = None,
        load: Callable[[], AppSettings] | None = None,
        *,
        asks: bool = True,
        environ: Mapping[str, str] | None = None,
        has_gear: bool = False,
    ) -> None:
        self._path = path
        self._load = load or (lambda: load_settings(path, environ))
        self._asks = asks
        self._environ = environ
        self._has_gear = has_gear
        try:
            self._store: SettingsStore | None = SettingsStore(path)
        except ConfigError:  # this user has no home folder, or ``load`` says what is wrong with the path
            self._store = None
        self._settings: AppSettings | None = None
        self._now: AppSettings | None = None  # what the files said when they could last be read
        self._seen: tuple[str | None, str | None] | None = None  # None: nobody has asked for the settings yet
        self._broken = False  # the file cannot be read, and the user was told so once
        self._error: ConfigError | None = None  # why they cannot be used, although the files can be read
        self._clicks: tuple[Click, ...] = ()  # since the last look
        self._waiting: tuple[Waiting, ...] = ()
        self._told: frozenset[object] = frozenset()
        self._misread: tuple[str, ...] = ()  # what the files have and nobody understands
        self._untold: tuple[str, ...] = ()  # those that the user of a window has not been told

    @property
    def settings(self) -> AppSettings:
        """What the program uses. The first time they are read, and all of them count: that is its start.

        Raises:
            ConfigError: they cannot be used.
        """
        if self._error is not None:
            raise type(self._error)(str(self._error))
        if self._settings is None:
            self._seen = self._digests()  # first: a change that comes meanwhile is seen at the next look
            self._settings = self._now = self._read()
        return self._settings

    @property
    def waiting(self) -> tuple[Waiting, ...]:
        """What the settings said at the last look, and this program does not use.

        What the user clicked to use since then is not in it, although it only counts at the next look.
        """
        given = [item for click in self._clicks for item in click.given]
        return tuple(item for item in self._waiting if item not in given)

    def look(self) -> SettingsChange | None:
        """What is new, for a host that is about to send a message. None if nothing is.

        After it, ``settings`` has what counts from now on. Not while a turn runs.
        """
        if self._seen is None:
            return None
        seen = self._digests()
        if seen == self._seen and not self._clicks:
            text = self._tell_misread()
            return SettingsChange((text,)) if text else None
        if self._settings is None:  # it could not start: this is another try
            return SettingsChange(reconnect=True)
        self._seen, problem = seen, ""
        try:
            self._now = self._read()
            self._broken = False
        except ConfigError as error:
            if seen[0] != UNREADABLE and not isinstance(error, CorruptFileError):
                # The file can be read, and does not fit the environment or the command line, as when the
                # profile that they name is gone, or its provider has a mistake. Nobody knows what the user
                # wants, so no message is sent.
                self._seen = (UNREADABLE, None)  # the next look reads it again
                self._error = error
                return SettingsChange(reconnect=True)
            if not self._broken:  # told once until it can be read, also if its problem changes
                problem = f"{error}. LM Chat goes on with the settings that it had."
            self._broken = True
        return self._use(problem)

    def _use(self, problem: str) -> SettingsChange | None:
        """Use what ``_now`` and the clicks say, and tell what is new, and ``problem``."""
        before, now = self._settings, self._now
        if before is None or now is None:
            return None
        found = compare(before, now, self._clicks, asks=self._asks, environ=self._environ)
        self._settings, self._waiting, self._clicks = found.settings, found.waiting, ()
        again, self._error = self._error is not None, None
        told, self._told = self._told, frozenset({found.problem, *(item.key for item in found.waiting)})
        about = [problem, self._tell_misread()]
        notices = [*filter(None, about), *found.lost, *filter(None, [found.news])]
        if found.problem and found.problem not in told:
            notices.append(found.problem)
        new = [item for item in found.waiting if item.key not in told]
        notices.extend(_texts(new))
        if self._has_gear and any(item.with_click for item in new):
            notices.append(_HOW)
        changed = found.settings != before
        if not notices and not again and not changed:
            return None
        return SettingsChange(tuple(notices), changed, reconnect=found.reconnect or again)

    def _read(self) -> AppSettings:
        """``_load``, and note what it does not understand. The log says it each time, as in any host."""
        with problems() as found:
            try:
                return self._load()
            finally:
                for text in found:
                    _LOG.warning("%s", text)
                told = set(self._misread) - set(self._untold)
                self._misread = tuple(found)
                if self._has_gear:  # what the user has corrected since then is not in it any more
                    self._untold = tuple(text for text in dict.fromkeys(found) if text not in told)

    def _tell_misread(self) -> str:
        """What the settings have wrong and the user was not told yet; "" for nothing."""
        untold, self._untold = self._untold, ()
        return _misread_text(untold) if untold else ""

    def _digests(self) -> tuple[str | None, str | None]:
        return (None, None) if self._store is None else self._store.digests()

    # ------------------------------------------------------------------ what the user does in this window

    def ask_again(self) -> None:
        """The user pressed "Ask again": ``stage_changes`` of the file that approves changes now waits."""
        self._clicks = tuple(  # this one is later
            replace(click, given=tuple(item for item in click.given if item.field != "stage_changes"))
            for click in self._clicks
        )
        if self._settings is None or self._settings.stage_changes is not StageChanges.APPROVE_WRITES:
            return
        self._settings = replace(self._settings, stage_changes=StageChanges.ASK)
        if self._now is not None:
            self._waiting = compare(self._settings, self._now, asks=self._asks, environ=self._environ).waiting
            self._told |= {item.key for item in self._waiting}  # they know: it was their click

    def apply_click(self, edit: SettingsEdit) -> SettingsLoad:
        """Write ``edit`` as ``SettingsStore.change``, and use at the next look all that it allows.

        See ``app.connection.Connection.apply_click``, which says who may call this. What ``edit`` did not
        change, such as a permission that another program wrote into the file, is not a click of the user, and
        waits as before.

        Raises:
            ConfigError: nothing was written, and nothing changes here.
        """
        clicked: list[tuple[AppSettings, AppSettings]] = []

        def noted(settings: AppSettings) -> AppSettings:
            changed = edit(settings)
            clicked.append((settings, changed))
            return changed

        load = (self._store or SettingsStore(self._path)).change(noted)
        before, after = clicked[-1]  # it can run more than once, and the last time is what was written
        if after.stage_changes is not before.stage_changes:  # less than the file can be more than in use
            before = replace(before, stage_changes=StageChanges.DENY_ALL)
        given = compare(before, after, asks=self._asks, environ=self._environ).waiting
        self._clicks = (*self._clicks, Click(tuple(item for item in given if item.with_click), after))
        if self._now is not None:  # this is what the file had, if it cannot be read at the next look
            permissions = [name for name, felt in FELT.items() if felt is Felt.PERMISSION]
            self._now = replace(self._now, **{name: getattr(after, name) for name in permissions})
        return load

    def use_waiting(self, item: Waiting) -> None:
        """The user clicked to use ``item`` of ``waiting`` in this window: it counts at the next look.

        See ``app.connection.Connection.use_waiting``, which says who may call this. If the settings do not
        say it any more by then, nothing happens.
        """
        if item.with_click:
            self._clicks = (*self._clicks, Click((item,)))
