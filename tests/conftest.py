# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures.

No test fakes ``omni`` or ``pxr``: the tests run against the real code and, for USD, the
real ``usd-core``. Anything that needs Kit runs in the Kit tests instead
(``scripts/run_kit_tests.ps1``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Variables that point at the user's home or at per-user data folders.
_HOME_VARIABLES = ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME")
# Overrides of where LM-Chat keeps its files. A test sets its own, never the developer's.
_STORAGE_VARIABLES = ("LM_CHAT_STORAGE_PATH",)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the home folder at a temporary directory, so no test writes to the real one.

    Covers ``HOME`` and ``USERPROFILE`` (and therefore ``Path.home()`` and
    ``os.path.expanduser``), the per-user data folders, and subprocesses, which inherit
    the environment.
    """
    home = tmp_path / "home"
    home.mkdir()
    for name in _HOME_VARIABLES:
        monkeypatch.setenv(name, str(home))
    for name in _STORAGE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", _home_getter(home))
    return home


def _home_getter(home: Path) -> classmethod[Path, [], Path]:
    """Build a ``Path.home`` replacement that returns ``home``."""

    def getter(_cls: type[Path]) -> Path:
        return home

    return classmethod(getter)
