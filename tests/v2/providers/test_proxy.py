# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The proxy of the environment: when it is used, what it receives, and what no message shows."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from orlandodorival.lm_chat.domain import ProviderErrorKind, TextDelta
from orlandodorival.lm_chat.providers._proxy import Proxy, ProxyError, proxy_for

from .fake_server import SENTINEL_KEY, FakeServer, Script, collect, sse
from .proxy_server import running_proxy
from .test_transport import ADAPTERS, REQUEST, Adapter, each_adapter, errors_of

SENTINEL_PW = "p@ss/SENTINEL"  # it has to be escaped in an address
ESCAPED = "p%40ss%2FSENTINEL"
TOKEN = base64.b64encode(f"bob:{SENTINEL_PW}".encode()).decode()
OPENAI = ADAPTERS[0]
CLOSED_PORT = 9  # nothing listens there
MODEL_HOST = "model.invalid"  # no machine resolves it (RFC 6761), so only the proxy reaches it


def _url(monkeypatch: pytest.MonkeyPatch, server: str, **variables: str) -> str | None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    found = proxy_for(server)
    return None if found is None else found.url


def _port(url: str) -> int:
    port = urlsplit(url).port
    assert port is not None
    return port


# Which proxy


def test_each_scheme_has_its_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _url(monkeypatch, "http://m/v1") is None
    both = {"HTTP_PROXY": "http://one:1", "HTTPS_PROXY": "http://two:2", "ALL_PROXY": "http://all:3"}
    assert _url(monkeypatch, "http://m/v1", **both) == "http://one:1"
    assert _url(monkeypatch, "https://m/v1") == "http://two:2"
    monkeypatch.delenv("HTTP_PROXY")
    assert _url(monkeypatch, "http://m/v1") is None  # ALL_PROXY is not read


def test_the_lower_case_name_works_too(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _url(monkeypatch, "https://m/v1", https_proxy="http://two:2") == "http://two:2"


@pytest.mark.parametrize(
    ("value", "url"),
    [
        ("proxy:3128", "http://proxy:3128"),
        (" http://proxy ", "http://proxy:80"),
        ("https://proxy/", "https://proxy:443"),
        ("http://[2001:db8::1]:3128", "http://[2001:db8::1]:3128"),
        (f"http://bob:{ESCAPED}@proxy:3128", "http://proxy:3128"),
        ("CORP\\bob:pw@proxy:3128", "http://proxy:3128"),
        ("", None),
    ],
)
def test_the_forms_of_a_proxy_address(monkeypatch: pytest.MonkeyPatch, value: str, url: str | None) -> None:
    assert _url(monkeypatch, "https://m/v1", HTTPS_PROXY=value) == url


@pytest.mark.parametrize(
    "server",
    [
        "http://localhost:1234/v1",
        "http://LOCALHOST./v1",
        "http://models.localhost/v1",
        "http://127.0.0.1:1234/v1",
        "http://127.8.9.10/v1",
        "http://[::1]:1234/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "http://0.0.0.0:11434/v1",
        "http://user:pw@localhost/v1",
        "http://[::1/v1",  # not valid: the request says so
    ],
)
def test_this_machine_never_uses_a_proxy(monkeypatch: pytest.MonkeyPatch, server: str) -> None:
    assert _url(monkeypatch, server, HTTP_PROXY="http://proxy:3128") is None


@pytest.mark.parametrize(
    ("no_proxy", "server", "direct"),
    [
        ("*", "http://m.corp/v1", True),
        ("other, m.corp", "http://m.corp/v1", True),
        ("localhost 10.1.2.3 m.corp", "http://10.1.2.3:8000/v1", True),  # curl takes spaces too
        ("m.corp.", "http://m.corp/v1", True),
        ("CORP", "http://m.corp/v1", True),
        (".corp", "http://m.corp/v1", True),
        ("*.corp", "http://m.corp/v1", True),
        ("m.corp:8000", "http://m.corp:8000/v1", True),
        ("m.corp:80", "http://m.corp/v1", True),
        ("m.corp:8000", "http://m.corp/v1", False),
        ("orp", "http://m.corp/v1", False),
        ("other", "http://m.corp/v1", False),
        ("", "http://m.corp/v1", False),
        (" , ", "http://m.corp/v1", False),
        ("10.0.0.0/8", "http://10.1.2.3:8000/v1", True),
        ("10.1.2.3", "http://10.1.2.3:8000/v1", True),
        ("10.1.2.3:8000", "http://10.1.2.3:8000/v1", True),
        ("10.0.0.0/8", "http://11.1.2.3/v1", False),
        ("10.0.0.0/8", "http://m.corp/v1", False),
        ("2001:db8::/32", "http://[2001:db8::7]/v1", True),
        ("[2001:db8::7]:80", "http://[2001:db8::7]/v1", True),
        ("2001:db8::/32", "http://[2001:db9::7]/v1", False),
    ],
)
def test_no_proxy(monkeypatch: pytest.MonkeyPatch, no_proxy: str, server: str, direct: bool) -> None:
    url = _url(monkeypatch, server, HTTP_PROXY="http://proxy:3128", NO_PROXY=no_proxy)
    assert url == (None if direct else "http://proxy:3128")


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_the_password_goes_only_to_the_proxy(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    """In a tunnel the request goes to the server, so there the password is only in what opens it."""
    monkeypatch.setenv(f"{scheme.upper()}_PROXY", f"http://bob:{ESCAPED}@proxy:3128")
    found = proxy_for(f"{scheme}://m/v1")
    assert found is not None
    header = {"Proxy-Authorization": f"Basic {TOKEN}"}
    used, other = found.request_headers, found.connect_headers
    if scheme == "https":
        used, other = other, used
    assert (used, other) == (header, {})


# What it receives


@each_adapter
async def test_requests_go_through_the_proxy(
    server: FakeServer, adapter: Adapter, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    server.script("POST", adapter.path, Script(status=500, body='{"error": {"message": "from the model"}}'))
    server.script("GET", "/v1/models", Script(status=500, body='{"error": {"message": "from the model"}}'))
    caplog.set_level(logging.DEBUG)
    async with running_proxy({f"{MODEL_HOST}:8000": _port(server.base_url)}) as proxy:
        monkeypatch.setenv("HTTP_PROXY", f"http://bob:{ESCAPED}@127.0.0.1:{proxy.port}")
        errors = await errors_of(adapter.at(f"http://{MODEL_HOST}:8000/v1"))

    assert [e.message for e in errors] == ["HTTP 500: from the model"] * 2
    assert [r.line.split("?")[0].split(" ")[1] for r in proxy.requests] == [
        f"http://{MODEL_HOST}:8000{adapter.path}",
        f"http://{MODEL_HOST}:8000/v1/models",
    ]
    assert [r.headers["proxy-authorization"] for r in proxy.requests] == [f"Basic {TOKEN}"] * 2
    assert len(server.requests) == 2
    assert SENTINEL_PW not in caplog.text
    assert TOKEN not in caplog.text


async def test_an_answer_is_streamed_through_the_proxy(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    hello = sse({"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}]})
    server.script("POST", OPENAI.path, Script(chunks=(hello, sse("[DONE]"))))
    async with running_proxy({MODEL_HOST: _port(server.base_url)}) as proxy:
        monkeypatch.setenv("HTTP_PROXY", f"127.0.0.1:{proxy.port}")
        events = await collect(OPENAI.at(f"http://{MODEL_HOST}/v1"), REQUEST)
    assert events[0] == TextDelta("Hello")
    assert "proxy-authorization" not in proxy.requests[0].headers


async def test_an_https_server_gets_a_tunnel_and_the_proxy_never_sees_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with running_proxy() as proxy:
        monkeypatch.setenv("HTTPS_PROXY", f"http://bob:{ESCAPED}@127.0.0.1:{proxy.port}")
        (error, _) = await errors_of(OPENAI.at(f"https://{MODEL_HOST}/v1"))

    assert proxy.requests[0].line == f"CONNECT {MODEL_HOST}:443 HTTP/1.1"
    assert proxy.requests[0].headers["proxy-authorization"] == f"Basic {TOKEN}"
    assert "authorization" not in proxy.requests[0].headers
    assert proxy.tunneled[:2] == b"\x16\x03"  # a TLS handshake: nothing goes to the server in the clear
    assert SENTINEL_KEY.encode() not in proxy.tunneled
    assert TOKEN.encode() not in proxy.tunneled
    assert error.kind is ProviderErrorKind.NETWORK
    assert f"{MODEL_HOST} through the proxy http://127.0.0.1:{proxy.port} (HTTPS_PROXY)" in error.message


@each_adapter
async def test_a_local_server_is_reached_directly(
    server: FakeServer, adapter: Adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.script("GET", "/v1/models", Script(body='{"data": [], "models": []}'))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{CLOSED_PORT}")
    assert tuple(await adapter.at(server.base_url).list_models()) == ()


async def test_the_netrc_file_is_not_read(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With aiohttp's ``trust_env``, the password in it goes to the model server."""
    netrc = tmp_path / "netrc"
    netrc.write_text(f"default login bob password {SENTINEL_PW}\n", encoding="utf-8")
    monkeypatch.setenv("NETRC", str(netrc))
    server.script("GET", "/v1/models", Script(body='{"data": [], "models": []}'))
    async with running_proxy({f"{MODEL_HOST}:8000": _port(server.base_url)}) as proxy:
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.port}")
        await ADAPTERS[1].at(f"http://{MODEL_HOST}:8000/v1").list_models()  # its key is in another header
    assert "authorization" not in proxy.requests[0].headers
    assert "proxy-authorization" not in proxy.requests[0].headers


# What goes wrong


def _assert_no_credentials(text: str) -> None:
    for secret in (SENTINEL_PW, ESCAPED, TOKEN, "SENTINEL", "bob"):
        assert secret not in text


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (f"socks5://bob:{ESCAPED}@proxy:1080", "HTTPS_PROXY names a socks5:// proxy, and only http:// and"),
        (f"http://bob:{ESCAPED}@", "HTTPS_PROXY is not a valid proxy address"),
        (f"http://bob:{ESCAPED}@proxy:port", "HTTPS_PROXY is not a valid proxy address"),
        (f"http://bob:{ESCAPED}@proxy:0", "HTTPS_PROXY is not a valid proxy address"),
        ("http://bob:12/SENTINEL@proxy:3128", "HTTPS_PROXY is not a valid proxy address"),
        ("http://bob:12#SENTINEL@proxy:3128", "HTTPS_PROXY is not a valid proxy address"),
        ("http://bob:12?SENTINEL@proxy:3128", "HTTPS_PROXY is not a valid proxy address"),
        ("bob:SENTINEL://x@proxy:3128", "HTTPS_PROXY is not a valid proxy address"),
        ("http://pro xy:3128", "HTTPS_PROXY is not a valid proxy address"),
        ("http://[::1:3128", "HTTPS_PROXY is not a valid proxy address"),
    ],
)
async def test_a_proxy_that_cannot_be_used_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str, message: str
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", value)
    with pytest.raises(ProxyError):
        proxy_for("https://m/v1")
    caplog.set_level(logging.DEBUG)
    for error in await errors_of(OPENAI.at("https://m/v1")):
        assert error.message.startswith(message)
        assert (error.kind, error.retryable) == (ProviderErrorKind.NETWORK, False)
        _assert_no_credentials(error.message)
    _assert_no_credentials(caplog.text)


@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_a_proxy_that_does_not_answer_is_named(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    variable = f"{scheme.upper()}_PROXY"
    monkeypatch.setenv(variable, f"http://bob:{ESCAPED}@127.0.0.1:{CLOSED_PORT}")
    for error in await errors_of(OPENAI.at(f"{scheme}://{MODEL_HOST}/v1")):
        assert error.message == (
            f"cannot reach the proxy http://127.0.0.1:{CLOSED_PORT} ({variable}) (ClientProxyConnectionError)"
        )


@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_a_proxy_that_wants_a_password_says_so(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    async with running_proxy() as proxy:
        proxy.refuse_with, proxy.refusal_body = 407, f"bob:{SENTINEL_PW} is wrong"
        monkeypatch.setenv(f"{scheme.upper()}_PROXY", f"http://bob:{ESCAPED}@127.0.0.1:{proxy.port}")
        errors = await errors_of(OPENAI.at(f"{scheme}://{MODEL_HOST}/v1"))
    for error in errors:
        assert "asks for a user and a password, or does not accept" in error.message
        assert (error.kind, error.status, error.retryable) == (ProviderErrorKind.NETWORK, 407, False)
        _assert_no_credentials(error.message)


async def test_a_tunnel_that_the_proxy_cannot_open_can_be_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with running_proxy() as proxy:
        proxy.refuse_with = 502
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{proxy.port}")
        errors = await errors_of(OPENAI.at(f"https://{MODEL_HOST}/v1"))
    for error in errors:
        assert f"(HTTPS_PROXY) did not connect to {MODEL_HOST} (HTTP 502)" in error.message
        assert (error.kind, error.status, error.retryable) == (ProviderErrorKind.NETWORK, 502, True)


async def test_an_error_page_of_the_proxy_has_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    async with running_proxy() as proxy:
        proxy.refuse_with, proxy.refusal_body = 502, f"no route for {SENTINEL_PW} {ESCAPED} {TOKEN}"
        monkeypatch.setenv("HTTP_PROXY", f"http://bob:{ESCAPED}@127.0.0.1:{proxy.port}")
        errors = await errors_of(OPENAI.at(f"http://{MODEL_HOST}/v1"))
    assert {e.message for e in errors} == {"HTTP 502: no route for [redacted] [redacted] [redacted]"}


def test_repr_has_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for scheme in ("http", "https"):
        monkeypatch.setenv(f"{scheme.upper()}_PROXY", f"http://bob:{ESCAPED}@proxy:3128")
        found = proxy_for(f"{scheme}://m/v1")
        assert isinstance(found, Proxy)
        _assert_no_credentials(repr(found))
        assert found.secrets
