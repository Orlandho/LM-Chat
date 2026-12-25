# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The MCP servers that LM Chat uses, in the settings panel: their list, and the form of one (LMCHAT-128).

A server is a program that runs with the rights of the user, so a new command line is shown whole before it
goes into the settings, and so is that of one that is turned on, because any program can have written it into
the file (``command_line``, asked by ``app.settings_panel``). The values of its variables are
often keys: the form shows their names, takes new values, and gives none back.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial

from ..tools._text import one_line
from ..tools.mcp import McpServerConfig, McpServerState
from ._panel_page import Page, quoted
from .panel_state import Kind, Row
from .settings import AppSettings

SERVER_RISK = (
    "This program will run on this computer with your rights, each time LM Chat connects. Go on only if you "
    "know it and trust it."
)
SERVERS_RISK = (
    "Each of these programs will run on this computer with your rights, each time LM Chat connects. Go on "
    "only if you know them and trust them."
)
_NAME, _COMMAND, _ARGS, _VARIABLE, _VALUE = (
    f"server.{field}" for field in ("name", "command", "args", "variable", "value")
)


def add_server_list(
    page: Page,
    settings: AppSettings,
    saved: AppSettings,
    *,
    running: Iterable[McpServerState],
    notes: Mapping[str, str],
    open_form: Callable[[McpServerConfig | None], None],
) -> None:
    """A row for each server of ``settings``, what the user has now. ``saved`` is what the file has.

    ``running`` are the servers of the chat, and ``notes`` has what to say about a server, by name.
    """
    states = {state.name: state for state in running}
    names = [server.name for server in settings.mcp_servers]
    for number, server in enumerate(settings.mcp_servers):
        key = f"server:{server.name}:{number}"
        twice = names.count(server.name) > 1
        note = "The file has this name twice, so change it there." if twice else notes.get(server.name, "")
        edit = page.button(f"{key}:edit", "Edit", partial(open_form, server), enabled=not twice)
        if server not in saved.mcp_servers:
            text = "Not saved yet"
        elif not (server.enabled and settings.use_mcp_servers):
            text = "Off"
        else:
            text = _how_it_is(states.get(server.name))
        page.add(Row(key, Kind.ITEM, one_line(server.name), text, note=note, buttons=(edit,)))
    texts = [f"{quoted(name)}: {note}" for name, note in notes.items() if name not in names]
    if saved.skipped_mcp_servers:
        texts.append("The file has servers that LM Chat cannot use. The tab General says why.")
    add = page.button("server.new", "Add server", partial(open_form, None))
    page.add(Row("server.new", Kind.NOTE, help=" ".join(texts), buttons=(add,)))


def _how_it_is(state: McpServerState | None) -> str:
    if state is None:
        return "Not started"
    if state.starting:
        return "Still starting"
    if not state.runs:
        return "Not running. The log says why"
    return "Running, 1 tool" if state.tools == 1 else f"Running, {state.tools} tools"


class ServerForm:
    """What the user types about one server. ``old`` None: a new one.

    A click that cannot be done raises a ValueError with a text for the user.
    """

    def __init__(self, old: McpServerConfig | None) -> None:
        self.old = old
        start = old or McpServerConfig("", "")
        self._start = {_NAME: start.name, _COMMAND: start.command, _ARGS: "\n".join(start.args)}
        self._typed = {**self._start, _VARIABLE: "", _VALUE: ""}
        self._enabled = start.enabled
        self._env = dict(start.env)

    @property
    def changed(self) -> bool:
        """Whether something is different, so that leaving the form would lose it."""
        old = self.old or McpServerConfig("", "")
        same = (self._enabled, self._env) == (old.enabled, dict(old.env))
        return not same or self._typed != {**self._start, _VARIABLE: "", _VALUE: ""}

    def add_rows(self, page: Page) -> None:
        """Put the fields into ``page``."""
        page.heading("server", f"MCP server {quoted(self.old.name)}" if self.old else "New MCP server")
        self._field(page, Row(_NAME, Kind.TEXT, "Name"))
        page.add(Row("server.enabled", Kind.SWITCH, "Turned on", value=self._enabled), self._switch)
        self._field(
            page, Row(_COMMAND, Kind.TEXT, "Command", "Only the program, such as npx, or the path to it.")
        )
        # A line break inside one of them would make two of it.
        whole = self.old is None or not any("\n" in arg for arg in self.old.args)
        self._field(
            page,
            Row(
                _ARGS,
                Kind.LINES,
                "Arguments",
                "One on each line, without quotes. They are shown here, so a key goes into a variable.",
                enabled=whole,
                note="" if whole else "One of them has a line break, so change them in the settings file.",
            ),
        )
        for name in self._env:
            remove = page.button(f"server.remove:{name}", "Remove", partial(self._env.__delitem__, name))
            page.add(
                Row(
                    f"server.env:{name}",
                    Kind.ITEM,
                    one_line(name),
                    "It has a value, not shown here.",
                    buttons=(remove,),
                )
            )
        help_text = "For this program only. The name of one that is there gives it a new value."
        self._field(page, Row(_VARIABLE, Kind.TEXT, "Variable", help_text))
        add = page.button("server.add_variable", "Add variable", self._add_variable)
        page.add(
            Row(
                _VALUE,
                Kind.SECRET,
                "Value of the variable",
                typed=bool(self._typed[_VALUE]),
                buttons=(add,),
            ),
            partial(self._type, _VALUE),
        )

    def _field(self, page: Page, row: Row) -> None:
        page.add(replace(row, value=self._typed[row.key]), partial(self._type, row.key))

    def _type(self, key: str, value: str | bool) -> None:
        self._typed[key] = str(value)

    def _switch(self, value: str | bool) -> None:
        self._enabled = bool(value)

    def _add_variable(self) -> None:
        name = self._typed[_VARIABLE].strip()
        if not name or "=" in name or not name.isprintable():
            raise ValueError("A variable needs a name, without the sign =.")
        self._env[name] = self._typed[_VALUE]
        self._typed[_VARIABLE] = self._typed[_VALUE] = ""

    @property
    def typed_secrets(self) -> tuple[str, ...]:
        """The key of the row with the value of a variable, while one is typed. See ``PanelState.typed``."""
        return (_VALUE,) if self._typed[_VALUE] else ()

    def forget_value(self) -> None:
        """Forget the value typed for a variable that is not added yet, and the name with it."""
        if self._typed[_VALUE]:
            self._typed[_VARIABLE] = self._typed[_VALUE] = ""

    def finish(self, others: Iterable[str]) -> McpServerConfig:
        """The server as typed. ``others`` are the names of the other servers. Raises ValueError."""
        if self._typed[_VARIABLE] or self._typed[_VALUE]:
            self._add_variable()
        name, command = self._typed[_NAME].strip(), self._typed[_COMMAND].strip()
        if not name or not command:
            raise ValueError("An MCP server needs a name and a command.")
        if name in others:
            raise ValueError("Another MCP server has that name.")
        if self.old is not None and self._typed[_ARGS] == self._start[_ARGS]:
            args = self.old.args
        else:
            args = tuple(line for line in self._typed[_ARGS].splitlines() if line.strip())
        return McpServerConfig(name, command, args, tuple(self._env.items()), self._enabled)

    def runs_something_new(self, server: McpServerConfig) -> bool:
        """Whether ``server`` is another program than before, or one that Apply starts, also for its new name.

        The window can have not started the old one: another program can have written it into the file.
        """
        old = self.old
        if old is None or (server.enabled and server != old):
            return True
        return (old.command, old.args, old.env) != (server.command, server.args, server.env)


def command_line(server: McpServerConfig) -> str:
    """What runs, whole: the program, its arguments, and the names of its variables."""
    line = one_line(shlex.join((server.command, *server.args)))
    names = ", ".join(one_line(name) for name, _value in server.env)
    return f"{line}\nWith a value for: {names}" if names else line


def what_starts(before: AppSettings, after: AppSettings) -> str:
    """The command lines of all the servers, if ``after`` turns them on and they were off. Else nothing."""
    if before.use_mcp_servers or not after.use_mcp_servers:
        return ""
    servers = (server for server in after.mcp_servers if server.enabled)
    return "\n\n".join(f"{quoted(server.name)}\n{command_line(server)}" for server in servers)
