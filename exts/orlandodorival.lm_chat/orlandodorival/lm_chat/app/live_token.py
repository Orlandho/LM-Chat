# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The token of the MCP server for the open stage, in a file of its own.

The file is ``live_server_token.json``, next to the settings file, readable by the owner only (``_files``).
It is not in the settings file, because people show that one to others when they ask for help. The token
is made once, so that the configuration of Claude Code or Codex stays right, and again when the user asks.

A file that other users of the computer could read is not trusted either: one that was copied back from
somewhere, or that somebody else put there, in a folder that they can write to. ``read_or_make``, which the
server uses when it starts, makes a new token then.

No error, log line or ``repr`` of this module has the token.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from ..live_server.security import new_token
from ._files import FILE_MODE, CorruptFileError, read_json_object, write_json_atomic
from .settings import default_settings_path

_LOG = logging.getLogger(__name__)

TOKEN_FILE = "live_server_token.json"  # noqa: S105 - the name of the file
_FIELD = "token"


class TokenStore:
    """Reads and writes the token at ``path``."""

    def __init__(self, path: Path | None = None) -> None:
        """Take the file: the one next to the settings file if none is given. Raises as ``user_path``."""
        self._path = default_settings_path().with_name(TOKEN_FILE) if path is None else path

    def read(self) -> str | None:
        """The token, or None if there is no file, or nothing in it that can be one.

        Raises:
            ConfigError: the file cannot be read.
        """
        try:
            data = read_json_object(self._path)
        except CorruptFileError:  # which is in the log already
            return None
        token = (data or {}).get(_FIELD)
        return token if isinstance(token, str) and token else None

    def read_or_make(self) -> str:
        """The token, a new one if there is none yet, or if others could read it.

        Raises:
            ConfigError: the file cannot be read or written.
        """
        token = self.read()
        if token is not None and self._is_open_to_others():
            _LOG.warning("other users of this computer could read %s, so its token is not used", self._path)
            token = None
        return token or self.renew()

    def renew(self) -> str:
        """Put a new token in the file, and return it.

        Raises:
            ConfigError: the file could not be written. The old token stays.
        """
        token = new_token()
        write_json_atomic(self._path, {_FIELD: token})
        _LOG.info("made a new token for the MCP server, in %s", self._path)
        return token

    def _is_open_to_others(self) -> bool:
        """Whether the permissions let other users read or write the file, where they mean something.

        In Windows the folder of the user's profile says who can. Some file systems keep no permissions, such
        as one of Windows in WSL: there every file looks open, and a new one would too.
        """
        if sys.platform == "win32":
            return False
        try:
            found = self._path.stat()
            if not found.st_mode & 0o077:
                return False
            if found.st_uid != os.geteuid():
                return True
            self._path.chmod(FILE_MODE)
            return not self._path.stat().st_mode & 0o077
        except OSError:
            return False
