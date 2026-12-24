# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``domain.redaction``: what counts as a key, and that no part of one stays."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain.redaction import named_secret, redact, url_secrets


def test_the_longest_secret_goes_first() -> None:
    """Else the end of the long one would stay in the text."""
    assert redact("a sk-1 and a sk-1-long", ("sk-1", "", "sk-1-long")) == "a [redacted] and a [redacted]"


@pytest.mark.parametrize(
    ("url", "secrets"),
    [
        ("https://models.example/v1", ()),
        ("https://me@models.example/v1?version=2&debug=true", ()),
        ("https://me:pw@models.example/v1", ("pw", "bWU6cHc=")),
        ("postgres://me:p%40ss@db.example/x", ("p%40ss", "p@ss", "bWU6cEBzcw==")),
        ("https://a-long-token@models.example", ("a-long-token", "YS1sb25nLXRva2VuOg==")),
        ("https://models.example/v1?key=a%2Blong%2Bkey", ("a%2Blong%2Bkey", "a+long+key")),
        ("https://[::1/v1", ()),  # not an address
        ("server.py", ()),
    ],
)
def test_the_keys_of_an_address(url: str, secrets: tuple[str, ...]) -> None:
    assert url_secrets(url) == secrets


@pytest.mark.parametrize(
    ("name", "value", "secrets"),
    [
        ("DEBUG", "1", ()),
        ("GITHUB_TOKEN", "abc", ("abc",)),
        ("GITHUB_TOKEN", "", ()),
        ("ANYTHING", "long-enough", ("long-enough",)),
        ("DB", "db://me:pw@host", ("db://me:pw@host", "pw", "bWU6cHc=")),
    ],
)
def test_a_value_counts_as_a_key_by_its_name_or_its_length(
    name: str, value: str, secrets: tuple[str, ...]
) -> None:
    assert named_secret(name, value) == secrets
