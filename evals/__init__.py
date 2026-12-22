# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Evaluation harness for the LM-Chat agent. See ``evals/README.md``.

Development tooling, not part of the Kit extension: nothing in ``exts/`` imports it. It
runs the real agent (loop, tools, provider adapters) on USD files with usd-core.
"""

from __future__ import annotations

import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent

# The extension is not an installed package. Make ``python -m evals`` work from a checkout.
_EXTENSION = str(REPO_ROOT / "exts" / "orlandodorival.lm_chat")
if _EXTENSION not in sys.path:
    sys.path.insert(0, _EXTENSION)
