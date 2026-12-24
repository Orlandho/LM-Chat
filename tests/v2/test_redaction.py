# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``domain.redaction``: what counts as a key, and that no part of one stays."""

from __future__ import annotations

import re
from urllib.parse import quote, unquote

import pytest

from orlandodorival.lm_chat.domain.redaction import argument_secrets, named_secrets, redact, url_secrets


def test_the_longest_secret_goes_first() -> None:
    """Else the end of the long one would stay in the text."""
    assert redact("a sk-1 and a sk-1-long", ("sk-1", "", "sk-1-long")) == "a [redacted] and a [redacted]"


@pytest.mark.parametrize(
    ("url", "secrets"),
    [
        ("https://models.example/v1", ()),
        ("https://me@models.example/v1?version=2&debug=true", ()),
        ("https://me:word@models.example/v1", ("word", "bWU6d29yZA==")),
        ("postgres://me:p%40ss@db.example/x", ("p%40ss", "p@ss", "bWU6cEBzcw==")),
        ("https://a-long-token@models.example", ("a-long-token", "YS1sb25nLXRva2VuOg==")),
        ("https://models.example/v1?key=a%2Blong%2Bkey", ("a%2Blong%2Bkey", "a+long+key")),
        ("https://mcp.example/s/sk-ak-0123456789abcdef/sse", ("sk-ak-0123456789abcdef",)),
        ("https://mcp.example/v1/\ud800abcdef0123456789", ()),  # not text: no error
        ("https://files.example/Projects/WarehouseSimulation2025.usd", ()),
        ("https://models.example/deployments/gpt-4o-mini-2024-07-18/chat", ()),  # the name of a model
        ("https://models.example/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent", ()),
        ("https://models.example/models/claude-haiku-4-5@20251001", ()),
        ("https://models.example/openai/v1.1/my%20models", ()),
        ("https://models.example/v1?key=abcd&api=abcd", ("abcd",)),
        ("https://me:x@models.example/v1", ()),  # no key at all: every x of a text would go
        ("https://[::1/v1", ()),  # not an address
        ("server.py", ()),
    ],
)
def test_the_keys_of_an_address(url: str, secrets: tuple[str, ...]) -> None:
    assert url_secrets(url) == secrets


@pytest.mark.parametrize(
    ("part", "key"),
    [
        ("k3yS3cret%2FAbCdEf123456%3D%3D", "k3yS3cret/AbCdEf123456=="),
        ("bot123456:AAabcdef0123456789xy", "AAabcdef0123456789xy"),
        ("v1;key=abcdef0123456789", "abcdef0123456789"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl", "eyJhbGciOiJIUzI1NiJ9"),
    ],
)
def test_a_key_in_a_path_is_hidden_however_a_server_quotes_it(part: str, key: str) -> None:
    secrets = url_secrets(f"https://mcp.example/{part}/v1")
    plain = unquote(part)
    quoted = [
        part,
        plain,
        quote(part),
        *(quote(plain, safe=safe) for safe in ("", "/", "/:", "=+:;,@", "/=+:;,@")),
    ]
    for text in (*quoted, *(re.sub("%..", lambda escape: escape[0].lower(), text) for text in quoted)):
        shown = redact(f"no such path: /{text}/v1", secrets)
        assert key not in unquote(unquote(shown)), text


@pytest.mark.parametrize(
    ("name", "value", "secrets"),
    [
        ("DEBUG", "1", ()),
        ("GITHUB_TOKEN", "abcd", ("abcd",)),
        ("GITHUB_TOKEN", "x", ()),
        ("ANYTHING", "long-enough", ("long-enough",)),
        ("DB", "db://me:word@host", ("db://me:word@host", "word", "bWU6d29yZA==")),
        ("HEADER", "Bearer abcd", ("Bearer abcd", "abcd")),
        ("HEADERS", '{"Authorization": "Bearer abcd"}', ('{"Authorization": "Bearer abcd"}', "abcd")),
        ("DB", "host=db password=word user=me", ("host=db password=word user=me", "word")),
    ],
)
def test_a_variable_holds_a_key_by_its_name_or_its_length(
    name: str, value: str, secrets: tuple[str, ...]
) -> None:
    assert named_secrets([("OTHER", "2"), (name, value)]) == secrets


@pytest.mark.parametrize(
    ("args", "secrets"),
    [
        (("-I", "/srv/my-server/server.py", "--root=/home/me/project2027", "--verbose"), ()),
        (("run", "--rm", "ghcr.io/example/server:1.2.3", "streamable-http-server"), ()),
        (("--api-key=abcd", "--auth-token", "efgh", "--key=x", "x"), ("abcd", "efgh")),
        (("--api-key", "--verbose"), ()),
        (("-e", "GITHUB_TOKEN=ghp_1", "image"), ("ghp_1",)),
        (("server", "ghp_0123456789abcdef"), ("ghp_0123456789abcdef",)),
        (("--header", "Authorization: Bearer abcd"), ("abcd",)),
        (("--header", "X-API-Key:abcd", "--header", "Accept: text/html"), ("abcd",)),
        (("keycloak:latest", "authors.txt", "/srv/keys/readme.txt", "basic"), ()),
        (("postgres://me:word@db.example/x?a=b",), ("word", "bWU6d29yZA==")),
        (("--db=postgres://me:word@db.example/x",), ("word", "bWU6d29yZA==")),
    ],
)
def test_the_keys_of_a_command_line_and_not_its_paths(
    args: tuple[str, ...], secrets: tuple[str, ...]
) -> None:
    assert argument_secrets(args) == secrets
