# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Import the v2 package in a clean interpreter, without Kit and without test mocks.

``tests/conftest.py`` mocks every ``omni``/``pxr`` import in-process, so this check
runs in a subprocess (``python -I``) where those mocks do not exist.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .package_scan import EXT_ROOT, scan

_SCRIPT = """
import importlib, importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
modules = json.loads(sys.argv[2])
has_pxr = importlib.util.find_spec("pxr") is not None
report = {"has_pxr": has_pxr, "imported": [], "pxr_after_core": None, "kit_runtime": []}
for name, needs_pxr in modules:
    if needs_pxr and not has_pxr:
        continue
    if needs_pxr and report["pxr_after_core"] is None:
        report["pxr_after_core"] = "pxr" in sys.modules
    importlib.import_module(name)
    report["imported"].append(name)
if report["pxr_after_core"] is None:
    report["pxr_after_core"] = "pxr" in sys.modules
report["kit_runtime"] = sorted(n for n in sys.modules if n.split(".")[0] in ("omni", "carb"))
print(json.dumps(report))
"""


def test_v2_imports_without_kit(tmp_path: Path) -> None:
    modules = [m for m in scan() if not m.imports_top_level("omni", "carb")]
    # Modules without pxr first, so the run can tell whether they pulled pxr in.
    ordered = sorted(modules, key=lambda m: (m.imports_top_level("pxr"), m.name))
    payload = json.dumps([[m.name, m.imports_top_level("pxr")] for m in ordered])
    # The legacy package __init__ may touch the home directory; keep it in tmp_path.
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}

    completed = subprocess.run(
        [sys.executable, "-I", "-c", _SCRIPT, str(EXT_ROOT), payload],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["kit_runtime"] == []
    assert report["pxr_after_core"] is False
    expected = [m.name for m in ordered if report["has_pxr"] or not m.imports_top_level("pxr")]
    assert report["imported"] == expected
