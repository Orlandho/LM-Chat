# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures.

No test fakes ``omni`` or ``pxr``: the tests run against the real code and, for USD, the
real ``usd-core``. Anything that needs Kit runs in the Kit tests instead
(``scripts/run_kit_tests.ps1``).
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

# Variables that point at the user's home or at per-user data folders.
_HOME_VARIABLES = ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME")
# What configures LM-Chat, and the proxies of this machine. A test sets its own, never the developer's.
_PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
_CONFIGURATION_VARIABLES = (
    "LM_CHAT_STORAGE_PATH",
    "LM_CHAT_SETTINGS_PATH",
    "LM_CHAT_PROVIDER",
    "LM_CHAT_BASE_URL",
    "LM_CHAT_MODEL",
    "LM_CHAT_APPROVAL_WITHOUT_WINDOW",
    "LM_CHAT_ACTIVITY_LOG",
    "LM_CHAT_ACTIVITY_DETAIL",
    *_PROXY_VARIABLES,
    *(name.lower() for name in _PROXY_VARIABLES),
)
_REAL_HOME: object = inspect.getattr_static(Path, "home")  # before a test replaces it


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the home folder at a temporary directory, so no test writes to the real one.

    Covers ``HOME`` and ``USERPROFILE`` (and therefore ``Path.home()`` and
    ``os.path.expanduser``), the per-user data folders, and subprocesses, which inherit
    the environment. Variables that configure LM-Chat or name a proxy are removed.
    """
    home = tmp_path / "home"
    home.mkdir()
    for name in _HOME_VARIABLES:
        monkeypatch.setenv(name, str(home))
    for name in _CONFIGURATION_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", _home_getter(home))
    return home


@pytest.fixture
def no_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user as in many containers: no ``HOME``, and an id that the system does not know."""
    for name in (*_HOME_VARIABLES, "HOMEDRIVE", "HOMEPATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", _REAL_HOME)
    if sys.platform != "win32":
        import pwd  # noqa: PLC0415 - not on Windows

        def unknown(uid: int) -> object:
            raise KeyError(f"getpwuid(): uid not found: {uid}")

        monkeypatch.setattr(pwd, "getpwuid", unknown)


def _home_getter(home: Path) -> classmethod[Path, [], Path]:
    """Build a ``Path.home`` replacement that returns ``home``."""

    def getter(_cls: type[Path]) -> Path:
        return home

    return classmethod(getter)
