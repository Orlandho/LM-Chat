# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the scripted user of the evaluations lets a program of a model do, and what not."""

from __future__ import annotations

import pytest

from evals.program_reader import why_refused

FINE = {
    "logic": "import math\ndef update(time, dt):\n    scene.set('/A', 'translate', (math.sin(time), 0, 0))",
    "a word for a door": "open = False\nif open:\n    print('open')",
    "a class with a state": "class Door:\n    def __init__(self):\n        self.state = 'shut'",
    "a text with a number": "print(f'{scene.distance(a, b):.2f}')",
}
REFUSED = {
    "the environment, through a format": (
        "print('{0.__init__.__globals__[sys].modules[os].environ}'.format(scene))",
        "uses .format,",
    ),
    "a format with a name of its own": (
        "one.format = 1\nshow = str.format\nshow('{0.x}', scene)",
        ".format,",
    ),
    "a format of a dict": ("'{a.x}'.format_map({'a': scene})", "uses .format_map,"),
    "another math for everybody": ("import math\nmath.dist = lambda a, b: 0", "changes .dist"),
    "math under another name": ("import math as m\nfor m.pi in (3, 4):\n    pass", "changes .pi"),
    "a file": ("open('/tmp/x')", "uses open"),
    "a file, in a question": ("if open and open('/tmp/x'):\n    pass", "uses open"),
    "the stage": ("print(stage)", "uses stage"),
    "a module": ("from os import path", "imports from os"),
    "a frame": ("def f():\n    yield\nf().gi_frame", "uses .gi_frame"),
}


@pytest.mark.parametrize("name", FINE)
def test_logic_is_approved(name: str) -> None:
    assert why_refused(FINE[name]) is None


@pytest.mark.parametrize("name", REFUSED)
def test_what_leads_out_of_the_scene_is_refused(name: str) -> None:
    code, reason = REFUSED[name]
    assert reason in (why_refused(code) or "")
