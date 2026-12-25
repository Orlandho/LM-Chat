# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The settings of the panel that are one field each: a list, with no code for any of them (LMCHAT-128).

``SETTINGS`` says for each field its tab, its texts, what is valid, the variable that wins over it, and the
value that takes protection away. ``app.settings_panel`` does the same with all of them. A new field of the
settings needs one more entry, and a test fails until it is here, or in the list there of what is not a
setting.

What is not one field is in ``app.settings_panel``: which provider is in use, its name and its key, and the
MCP servers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, cast

from ..agent.approval import ApprovalRule, StageChanges
from ..domain.errors import ConfigError
from ..domain.redaction import REDACTED, redact, url_secrets
from ..providers.base import ProviderKind
from .environment import (
    ACTIVITY_DETAIL_VARIABLE,
    ACTIVITY_LOG_VARIABLE,
    APPROVAL_VARIABLE,
    BASE_URL_VARIABLE,
    MODEL_VARIABLE,
    checked_address,
)
from .panel_state import Kind, Option, Tab
from .settings import MAX_TEMPERATURE, ActivityLog

PYTHON = "allow_python"
OLD_PYTHON = "allow_python_in_kit"
FIRST_MODEL = "The first one that the server lists"
APPROVE_RISK = (
    "Without asking, changes happen before you see them, deletions included. You can undo them. A change "
    "that can run code or contact another computer still asks, and so do Python and the tools of MCP servers."
)
PYTHON_RISK = (
    "Python can do anything that Omniverse can, also with your files, and in the command line anything that "
    "you can. LM Chat still asks before each run."
)
NO_WINDOW_RISK = (
    "If you approve plain changes, they happen where LM Chat runs without its window, and nobody sees them. "
    "Python and the tools of MCP servers stay refused there."
)
FILE_RISK = (
    "It holds for every AI client that starts this server, on any scene: each one can change it without a "
    "click from you. A file on the disk changes only if the client also names a copy with --save-to."
)


@dataclass(frozen=True, slots=True)
class Number:
    """Which numbers are valid. ``empty`` is the text that stands for None, the field that is not set."""

    low: float = 1
    high: float = math.inf
    whole: bool = True
    above_low: bool = False
    empty: str | None = None
    zero_too: bool = False

    @property
    def text(self) -> str:
        """What can be typed, such as "a whole number from 1024 to 65535"."""
        kind = "a whole number" if self.whole else "a number"
        if self.above_low:
            limits = f" above {self.low:g}" + ("" if math.isinf(self.high) else f", {self.high:g} at most")
        elif math.isinf(self.high):
            limits = f", {self.low:g} or more"
        else:
            limits = f" from {self.low:.0f} to {self.high:.0f}"
        other = "0, or " if self.zero_too or self.empty == "0" else ""
        return f"{other}{kind}{limits}" + (", or nothing" if self.empty == "" else "")

    def __call__(self, text: str) -> int | float | None:
        """The number in ``text``. Raises ValueError with what is valid."""
        text = text.strip()
        if self.empty is not None and text in ("", self.empty):
            return None
        try:
            value = int(text) if self.whole else float(text)
            finite = math.isfinite(value)
        except (ValueError, OverflowError):  # a whole number can be too large for the second one
            raise ValueError(f"It must be {self.text}.") from None
        fits = self.low < value <= self.high if self.above_low else self.low <= value <= self.high
        if (value == 0 and self.zero_too) or (fits and finite):
            return value
        raise ValueError(f"It must be {self.text}.")


_NAMES = "the name of a variable, such as OPENAI_API_KEY, or several with a comma between them"
_ADDRESS = "an http:// or https:// address with a host, such as http://localhost:1234/v1"


def _names(text: str) -> tuple[str, ...]:
    names = tuple(re.split(r"[\s,]+", text.strip())) if text.strip() else ()
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names):
        raise ValueError(f"It must be {_NAMES}. The key itself does not go here.")
    return names


def _address(text: str) -> str:
    if REDACTED in text:
        raise ValueError(f"Type the whole address: a part of it is not shown here, but {REDACTED}.")
    try:
        return checked_address(text.strip(), "The address")
    except ConfigError as error:
        raise ValueError(f"{error}.") from None


def _style(text: str) -> ActivityLog | None:
    return ActivityLog(text) if text else None


@dataclass(frozen=True, slots=True)
class Setting:
    """One field. ``path`` leads to it from ``AppSettings``, or from ``ProviderProfile`` if ``of_profile``.

    ``key`` is that of its row. ``parse`` makes the value from what is typed or chosen, and raises a
    ValueError whose text says what is valid. ``risky`` is the value that takes protection away, explained by
    ``risk``, and ``variable`` the one of the environment that wins over the field.
    ``older`` is a field for the same that is on or off too: the setting is on if one of the two is.
    """

    tab: Tab
    path: tuple[str, ...]
    kind: Kind
    label: str
    help: str = ""
    parse: Callable[[str], object] = str.strip
    valid: str = ""
    options: tuple[Option, ...] = ()
    placeholder: str = ""
    risky: object = None
    risk: str = ""
    variable: str = ""
    older: str = ""
    of_profile: bool = False

    @property
    def key(self) -> str:
        """The key of the row."""
        return f"profile.{self.path[-1]}" if self.of_profile else ".".join(self.path)

    def read(self, target: object) -> object:
        """The value in ``target``, the settings or a profile."""
        if self.older and getattr(target, self.older):
            return True
        for name in self.path:
            target = getattr(target, name)
        return target

    def write(self, target: Any, value: object) -> Any:  # noqa: ANN401 - the type of ``target``
        """``target`` with ``value``. Raises ValueError if it cannot have it."""
        if self.older and not value:
            target = replace(target, **{self.older: False})
        return _with(target, self.path, value)

    def show(self, value: object) -> str | bool:
        """``value`` as the row shows it, which ``parse`` reads again.

        What can be a key in an address is hidden. ``parse`` then asks for the whole address.
        """
        if value is None:
            return (self.parse.empty if isinstance(self.parse, Number) else "") or ""
        if isinstance(value, bool):
            return value
        if isinstance(value, float):
            return str(int(value)) if value.is_integer() else str(value)
        if isinstance(value, tuple):
            return ", ".join(cast("tuple[str, ...]", value))
        text = str(value.value) if isinstance(value, Enum) else str(value)
        return redact(text, url_secrets(text)) if self.parse is _address else text

    def words(self, value: object) -> str:
        """``value`` in the words of the row."""
        shown = self.show(value)
        if isinstance(shown, bool):
            return "on" if shown else "off"
        return next((option.label for option in self.options if option.value == shown), shown or "nothing")

    def older_note(self, target: object) -> str:
        """What to say while only the older field turns it on."""
        if not self.older or not getattr(target, self.older) or getattr(target, self.path[0]):
            return ""
        return (
            f"It is on in Omniverse only, by {self.older} of the settings file. For the command line too, "
            "turn it off and on."
        )


def _with(target: Any, path: tuple[str, ...], value: object) -> Any:  # noqa: ANN401 - any of the dataclasses
    name, *rest = path
    inner = _with(getattr(target, name), tuple(rest), value) if rest else value
    return replace(target, **{name: inner})


def _number(
    tab: Tab,
    path: tuple[str, ...],
    label: str,
    help: str,
    number: Number,
    *,
    options: tuple[Option, ...] = (),
    of_profile: bool = False,
) -> Setting:
    placeholder = "Server default" if number.empty == "" else ""
    return Setting(
        tab,
        path,
        Kind.NUMBER,
        label,
        help,
        number,
        number.text,
        options,
        placeholder,
        of_profile=of_profile,
    )


_OPTIONAL = Number(empty="")
_SECONDS = Number(0, whole=False, above_low=True)

PROFILE_SETTINGS: tuple[Setting, ...] = (
    Setting(
        Tab.MODEL,
        ("config", "base_url"),
        Kind.TEXT,
        "Server address",
        "With its version path, such as /v1.",
        _address,
        _ADDRESS,
        variable=BASE_URL_VARIABLE,
        of_profile=True,
    ),
    Setting(
        Tab.MODEL,
        ("default_model",),
        Kind.TEXT,
        "Model",
        placeholder=FIRST_MODEL,
        variable=MODEL_VARIABLE,
        of_profile=True,
    ),
    _number(
        Tab.MODEL,
        ("temperature",),
        "Temperature",
        "Low is more exact, high more varied. Claude does not use it.",
        Number(0, MAX_TEMPERATURE, whole=False, empty=""),
        options=(Option("0.2", "0.2, more exact"), Option("0.7", "0.7"), Option("1", "1, more varied")),
        of_profile=True,
    ),
    _number(
        Tab.MODEL,
        ("max_output_tokens",),
        "Longest answer, in tokens",
        "Thinking counts too.",
        _OPTIONAL,
        options=(Option("2000", "2000"), Option("8000", "8000")),
        of_profile=True,
    ),
    _number(
        Tab.MODEL,
        ("context_window",),
        "Context window, in tokens",
        "Only if the server does not tell it, or tells it wrong.",
        _OPTIONAL,
        of_profile=True,
    ),
    Setting(
        Tab.MODEL,
        ("config", "kind"),
        Kind.CHOICE,
        "Protocol",
        "How the server speaks. Most servers are OpenAI-compatible.",
        ProviderKind,
        options=(
            Option(ProviderKind.OPENAI_COMPAT, "OpenAI-compatible"),
            Option(ProviderKind.ANTHROPIC, "Anthropic"),
            Option(ProviderKind.GEMINI, "Gemini"),
        ),
        of_profile=True,
    ),
    Setting(
        Tab.MODEL,
        ("api_key_env",),
        Kind.TEXT,
        "Variable with the key",
        "If this variable of the system is set, its key goes before the saved one.",
        _names,
        _NAMES,
        of_profile=True,
    ),
    _number(
        Tab.MODEL,
        ("config", "request_timeout_s"),
        "Seconds to wait for an answer",
        "For each new piece of it.",
        _SECONDS,
        of_profile=True,
    ),
    _number(
        Tab.MODEL,
        ("config", "connect_timeout_s"),
        "Seconds to reach the server",
        "",
        _SECONDS,
        of_profile=True,
    ),
)

SETTINGS: tuple[Setting, ...] = (
    *PROFILE_SETTINGS,
    Setting(
        Tab.PERMISSIONS,
        ("stage_changes",),
        Kind.CHOICE,
        "When the AI wants to change the stage",
        parse=StageChanges,
        options=(
            Option(StageChanges.ASK, "Ask me each time", "You see the change and approve it."),
            Option(StageChanges.APPROVE_WRITES, "Approve without asking", "For plain changes only."),
            Option(StageChanges.DENY_ALL, "Never change anything", "The AI can only read the stage."),
        ),
        risky=StageChanges.APPROVE_WRITES,
        risk=APPROVE_RISK,
    ),
    Setting(
        Tab.PERMISSIONS,
        (PYTHON,),
        Kind.SWITCH,
        "Let the AI run Python",
        "It asks before each run.",
        risky=True,
        risk=PYTHON_RISK,
        older=OLD_PYTHON,
    ),
    Setting(
        Tab.PERMISSIONS,
        ("approval_without_window",),
        Kind.CHOICE,
        "With no window open",
        "For Omniverse on a server, where nobody can click.",
        ApprovalRule,
        options=(
            Option(ApprovalRule.DENY_ALL, "Deny every change"),
            Option(ApprovalRule.APPROVE_WRITES, "Approve plain changes"),
        ),
        risky=ApprovalRule.APPROVE_WRITES,
        risk=NO_WINDOW_RISK,
        variable=APPROVAL_VARIABLE,
    ),
    Setting(
        Tab.MCP,
        ("use_mcp_servers",),
        Kind.SWITCH,
        "Use MCP servers",
        "Their tools always ask before they run.",
    ),
    Setting(
        Tab.MCP,
        ("live_server", "enabled"),
        Kind.SWITCH,
        "Let another AI connect",
        "Each change waits for your click, always.",
    ),
    _number(
        Tab.MCP,
        ("live_server", "port"),
        "Port",
        "Another port needs the new lines in the other AI too.",
        Number(1024, 65535, zero_too=True),
    ),
    Setting(
        Tab.MCP,
        ("file_server", "allow_writes"),
        Kind.SWITCH,
        "Let them change the file",
        "For every AI that starts the command lmchat-mcp.",
        risky=True,
        risk=FILE_RISK,
    ),
    Setting(
        Tab.MCP,
        ("file_server", "save_on_exit"),
        Kind.SWITCH,
        "Save when the server stops",
        "Only to the copy named with --save-to.",
    ),
    _number(
        Tab.LIMITS,
        ("budgets", "max_tool_rounds"),
        "Steps for each question",
        "How many times the AI can use tools before it must answer.",
        Number(),
    ),
    _number(
        Tab.LIMITS,
        ("budgets", "max_calls_per_round"),
        "Changes or reads in one step",
        "What goes over the limit does not run.",
        Number(),
    ),
    _number(
        Tab.LIMITS,
        ("budgets", "max_repairs"),
        "Steps with a mistake",
        "How many times the AI can call a tool wrongly before it must answer.",
        Number(0),
    ),
    _number(
        Tab.LIMITS,
        ("budgets", "tool_timeout_s"),
        "Seconds for one tool",
        "For tools of MCP servers.",
        Number(0, 600, whole=False, above_low=True),
    ),
    _number(
        Tab.LIMITS,
        ("budgets", "approval_timeout_s"),
        "Seconds to wait for your approval",
        "0 waits until you answer. The command line always waits.",
        Number(0, whole=False, above_low=True, empty="0"),
    ),
    _number(
        Tab.LIMITS,
        ("mcp_start_timeout_s",),
        "Seconds for an MCP server to start",
        "Raise it for servers that download something first.",
        _SECONDS,
    ),
    Setting(Tab.GENERAL, ("save_history",), Kind.SWITCH, "Keep my chats", "Saved on this computer only."),
    Setting(
        Tab.GENERAL,
        ("activity_log",),
        Kind.CHOICE,
        "Activity record",
        "Lines in the log: which tools ran, when, and who approved them. No keys, and nothing you wrote.",
        _style,
        options=(
            Option("", "Usual: on only in Omniverse"),
            Option(ActivityLog.TEXT, "On, as text"),
            Option(ActivityLog.JSON, "On, as JSON"),
            Option(ActivityLog.OFF, "Off"),
        ),
        variable=ACTIVITY_LOG_VARIABLE,
    ),
    Setting(
        Tab.GENERAL,
        ("activity_detail",),
        Kind.SWITCH,
        "Add the texts of errors to it",
        "They can quote the chat or the stage.",
        variable=ACTIVITY_DETAIL_VARIABLE,
    ),
)
