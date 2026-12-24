# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Which text USD cannot read back, although it wrote it."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.scene.usd_text import unreadable

from .conftest import UsdApi

_VARIANT = "/World{v=one}Room"


def _text(written: str) -> str:
    return f'#usda 1.0\ndef Xform "Caña"\n{{\n    custom {written}\n}}\n'


@pytest.mark.parametrize("quick", [False, True], ids=["whole", "quick"])
@pytest.mark.parametrize("path", ["/World/Señal", _VARIANT], ids=["accent", "variant"])
@pytest.mark.parametrize(
    "written",
    [
        'pathExpression e = "%s"',
        'pathExpression e = "/World/A + %s//"',
        'pathExpression[] e = ["/World/A", "%s"]',
        'pathExpression e.timeSamples = {\n        0: "/World/A",\n        1: "%s",\n    }',
    ],
    ids=["alone", "in a sum", "array", "time sample"],
)
def test_an_expression_that_usd_cannot_read_is_found(
    usd: UsdApi, written: str, path: str, quick: bool
) -> None:
    reason = unreadable(_text(written % path), quick=quick)
    assert reason is not None
    assert "xpression" in reason
    assert unreadable(_text(written % "/World/Lamp"), quick=quick) is None


def test_quick_does_not_read_text_with_nothing_known_to_fail(
    usd: UsdApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit of a big stage must not wait for USD to read it all."""
    text = _text('pathExpression e = "/World/Lamp//"')

    def read(_extension: str) -> object:
        raise AssertionError("the text was read")

    monkeypatch.setattr(usd.Sdf.Layer, "CreateAnonymous", read)
    assert unreadable(text, quick=True) is None
    assert unreadable("#usda 1.0\n") is None
    assert unreadable(text) == "the text was read"
