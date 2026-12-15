# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app._files``: only new directories are made private; bad JSON is a ConfigError."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app._files import ensure_private_dir, read_json_object
from orlandodorival.lm_chat.domain import ConfigError

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")


@posix_only
def test_new_directories_are_private_existing_ones_are_left_alone(tmp_path: Path) -> None:
    existing = tmp_path / "chosen"
    existing.mkdir()
    existing.chmod(0o755)
    ensure_private_dir(existing / "a" / "b")
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755
    assert stat.S_IMODE((existing / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((existing / "a" / "b").stat().st_mode) == 0o700
    ensure_private_dir(existing)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755


def test_existing_directory_is_not_chmodded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []

    def record(self: Path, mode: int) -> None:
        del mode
        calls.append(self)

    monkeypatch.setattr(Path, "chmod", record)
    ensure_private_dir(tmp_path)
    assert calls == []
    ensure_private_dir(tmp_path / "new" / "deeper")
    assert sorted(calls) == [tmp_path / "new", tmp_path / "new" / "deeper"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"n": ' + "9" * 5000 + "}", "not JSON this app can read"),
        ("[" * 100_000 + "]" * 100_000, "not JSON this app can read"),
        ("{nope", "not valid JSON"),
        ("[]", "does not hold a JSON object"),
    ],
)
def test_unreadable_json_is_a_config_error(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "f.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        read_json_object(path)
