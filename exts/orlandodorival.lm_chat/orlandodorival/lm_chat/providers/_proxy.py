# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The proxy that the environment names for a model server. Standard library only.

``HTTP_PROXY`` is for ``http://`` servers and ``HTTPS_PROXY`` for ``https://`` ones, in capitals or
in lower case (lower case wins), and ``NO_PROXY`` lists the hosts that go without: names, which
cover their subdomains, ``host:port``, addresses, networks such as ``10.0.0.0/8``, or ``*`` for all.
Commas or spaces separate them, as in curl.
``ALL_PROXY`` is not read, and neither are the proxy settings of Windows and macOS. A server on this
machine never goes through a proxy, whatever the variables say.

aiohttp can do part of this with ``trust_env``. It is not used because it also reads ``~/.netrc``,
and sends the password that it finds there for the model server's host.

A proxy address often holds a user and a password. They leave this module only in the headers for the
proxy and in ``Proxy.secrets``; no message and no ``repr`` shows them.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from urllib.parse import SplitResult, unquote, urlsplit
from urllib.request import getproxies_environment

_DEFAULT_PORTS = {"http": 80, "https": 443}
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*", re.IGNORECASE)
_NOT_IN_A_HOST = re.compile(r"[\s\\]")
_BETWEEN_HOSTS = re.compile(r"[,\s]+")


class ProxyError(Exception):
    """The environment names a proxy that cannot be used. The message has no credentials."""


@dataclass(frozen=True, slots=True)
class Proxy:
    """How to reach one server through a proxy.

    The proxy sees a request to an ``http://`` server whole, so its password goes in
    ``request_headers``. For an ``https://`` server it only opens a tunnel, asked for with
    ``connect_headers``; there the password must not be in the request, which goes to the server.
    """

    url: str  # scheme, host and port only
    variable: str  # the environment variable that named it
    request_headers: dict[str, str] = field(default_factory=dict[str, str], repr=False)
    connect_headers: dict[str, str] = field(default_factory=dict[str, str], repr=False)
    secrets: tuple[str, ...] = field(default=(), repr=False)

    @property
    def name(self) -> str:
        """The proxy for a message: its address and where it was set."""
        return f"the proxy {self.url} ({self.variable})"


def proxy_for(url: str) -> Proxy | None:
    """The proxy for requests to ``url``, or None to connect directly.

    Raises:
        ProxyError: the environment names one that is not valid, or not an HTTP proxy.
    """
    try:
        server = urlsplit(url)
        host, port = server.hostname, server.port
    except ValueError:
        return None  # not a valid address: the request itself fails, and says so
    if not host or _is_this_machine(host):
        return None
    proxies = getproxies_environment()
    address = proxies.get(server.scheme, "").strip()
    if not address or _bypassed(host, port or _DEFAULT_PORTS[server.scheme], proxies.get("no", "")):
        return None
    return _parse(address, f"{server.scheme.upper()}_PROXY", tunnel=server.scheme == "https")


def _ip(host: str) -> IPv4Address | IPv6Address | None:
    try:
        address = ip_address(host)
    except ValueError:
        return None
    mapped = address.ipv4_mapped if isinstance(address, IPv6Address) else None
    return address if mapped is None else mapped


def _is_this_machine(host: str) -> bool:
    name = host.lower().rstrip(".")
    address = _ip(name)
    if address is None:
        return name == "localhost" or name.endswith(".localhost")
    return address.is_loopback or address.is_unspecified  # 0.0.0.0 also reaches this machine


def _bypassed(host: str, port: int, no_proxy: str) -> bool:
    """True when an entry of ``NO_PROXY`` names the server."""
    name = host.lower().rstrip(".")
    address = _ip(name)
    for entry in _BETWEEN_HOSTS.split(no_proxy.lower()):
        if entry == "*":
            return True
        for text in (entry, entry.removesuffix(f":{port}")):
            if address is not None and _in_network(address, text):
                return True
            domain = text.removeprefix("*").strip(".")
            if domain and (name == domain or name.endswith(f".{domain}")):
                return True
    return False


def _in_network(address: IPv4Address | IPv6Address, entry: str) -> bool:
    try:
        return address in ip_network(entry.strip("[]"), strict=False)
    except ValueError:  # a host name
        return False


def _parse(address: str, variable: str, *, tunnel: bool) -> Proxy:
    """The proxy at ``address``. One without a scheme, ``proxy:3128``, is an HTTP proxy, as in curl."""
    not_valid = ProxyError(
        f"{variable} is not a valid proxy address. It looks like http://proxy.example:3128, and in a user "
        "or a password, characters such as # and / are written as %23 and %2F"
    )
    scheme = address.partition("://")[0] if "://" in address else ""
    if scheme and not _SCHEME.fullmatch(scheme):
        raise not_valid
    try:
        parts = urlsplit(address if scheme else f"http://{address}")
        host, port = parts.hostname, parts.port
    except ValueError:
        raise not_valid from None
    if parts.scheme not in _DEFAULT_PORTS:
        raise ProxyError(
            f"{variable} names a {parts.scheme}:// proxy, and only http:// and https:// proxies can be used. "
            "Change it, or add the model server to NO_PROXY"
        )
    # With an unescaped "/" or "#" in the password, what looks like the host is part of the user or the
    # password, and the host is shown.
    cut = parts.path.strip("/") or parts.query or parts.fragment
    if not host or _NOT_IN_A_HOST.search(host) or port == 0 or cut:
        raise not_valid
    if ":" in host:
        host = f"[{host}]"  # IPv6
    url = f"{parts.scheme}://{host}:{port or _DEFAULT_PORTS[parts.scheme]}"
    headers, secrets = _credentials(parts)
    none: dict[str, str] = {}
    return Proxy(url, variable, none if tunnel else headers, headers if tunnel else none, secrets)


def _credentials(parts: SplitResult) -> tuple[dict[str, str], tuple[str, ...]]:
    """The header for the user and password of a proxy address, and what must never be shown."""
    if parts.username is None and parts.password is None:
        return {}, ()
    user, password = unquote(parts.username or ""), unquote(parts.password or "")
    token = base64.b64encode(f"{user}:{password}".encode(errors="surrogateescape")).decode()
    # A proxy can also take a token as the user, with no password.
    secrets = (token, password or user, parts.password or parts.username or "")
    return {"Proxy-Authorization": f"Basic {token}"}, tuple(s for s in secrets if s)
