# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Orlando Dorival
"""The autouse fixture in ``conftest.py`` keeps every test away from the real home folder."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_home_is_inside_the_test_temp_dir(tmp_path: Path) -> None:
    assert Path.home().is_relative_to(tmp_path)
    assert Path(os.environ["HOME"]).is_relative_to(tmp_path)
    assert Path(os.environ["USERPROFILE"]).is_relative_to(tmp_path)
    assert Path(os.path.expanduser("~")).is_relative_to(tmp_path)


def test_subprocesses_inherit_the_isolated_home(tmp_path: Path) -> None:
    code = "import pathlib; print(pathlib.Path.home())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert Path(result.stdout.strip()).is_relative_to(tmp_path)
