# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The lines that connect other AIs to the MCP servers of LM Chat.

``setup_lines`` is for the server of the open stage, and ``file_setup_lines`` for the one of a USD file, which
the other AI starts itself (docs/MCP_SERVER.md).

Checked with Claude Code 2.1.358 and Codex 0.180.0 on 2026-12-24:

- Claude Code (https://code.claude.com/docs/en/mcp) keeps the header, with the token, in ``~/.claude.json``,
  which only the user can read. Without ``--scope`` the server is there only in the folder where the line
  ran. That is on purpose: a session in another folder, which can hold files of somebody else, cannot read
  the stage.
- Codex (https://learn.chatgpt.com/docs/extend/mcp) keeps in ``~/.codex/config.toml`` only the name of an
  environment variable, and reads the token from it when it starts. It has no option for the token itself.

The address is 127.0.0.1 and not ``localhost``, which can stand for the IPv6 address, where nothing listens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SERVER_NAME = "lm-chat-live"  # as the client shows it; ``mcp_server/`` is "lm-chat" in the documentation
FILE_SERVER_NAME = "lm-chat"
FILE_COMMAND = "lmchat-mcp"  # of the Python package (pyproject.toml)
STAGE_PLACE = "<path-to>/scene.usda"
TOKEN_VARIABLE = "LM_CHAT_MCP_TOKEN"  # noqa: S105 - the name of a variable
# Where the token goes until the user asks to see it. The signs make a line that is pasted like this fail.
HIDDEN_TOKEN = "<press-Show-the-token>"  # noqa: S105 - no token


@dataclass(frozen=True, slots=True)
class SetupLines:
    """What to paste. ``token_note`` says what to do with ``codex_token``, which depends on the system."""

    claude_code: str = field(repr=False)
    codex: str
    codex_token: str = field(repr=False)
    token_note: str


def setup_lines(url: str, token: str | None, *, windows: bool) -> SetupLines:
    """The lines for the server at ``url``. ``token`` None leaves ``HIDDEN_TOKEN`` in its place."""
    shown = token or HIDDEN_TOKEN
    if windows:
        variable = f'setx {TOKEN_VARIABLE} "{shown}"'
        note = (
            "Codex reads the token from an environment variable. Paste this in PowerShell, once: Windows "
            "keeps it for your user. Then open a new terminal, or restart the Codex app: what was "
            "open already does not see it."
        )
    else:
        variable = f'export {TOKEN_VARIABLE}="{shown}"'
        note = (
            "Codex reads the token from an environment variable. Paste this in the terminal where you start "
            "Codex, each time, or add it to your ~/.profile."
        )
    return SetupLines(
        f'claude mcp add --transport http {SERVER_NAME} {url} --header "Authorization: Bearer {shown}"',
        f"codex mcp add {SERVER_NAME} --url {url} --bearer-token-env-var {TOKEN_VARIABLE}",
        variable,
        note,
    )


def file_setup_lines(settings: Path | None = None) -> tuple[str, str]:
    """For the MCP server for a USD file: the line of Claude Code, and the JSON of Claude Desktop and others.

    The user puts the scene in the place of ``STAGE_PLACE``. ``settings`` is the settings file if it is not
    the usual one: these programs give a server only a few variables, so it would not know
    (docs/MCP_SERVER.md).
    """
    args = ["--stage", STAGE_PLACE]
    line = f'claude mcp add --transport stdio {FILE_SERVER_NAME} -- {FILE_COMMAND} --stage "{STAGE_PLACE}"'
    if settings is not None:
        args += ["--settings", str(settings)]
        line += f' --settings "{settings}"'
    servers = {"mcpServers": {FILE_SERVER_NAME: {"command": FILE_COMMAND, "args": args}}}
    return line, json.dumps(servers, indent=2, ensure_ascii=False)
