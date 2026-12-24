# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Record and replay provider HTTP streams through a server on 127.0.0.1.

Live: ``RecordingProxy`` forwards each request to the real API and keeps the request
body and the response stream. Replay: ``ReplayServer`` answers with the recorded
streams in order. In both cases the agent uses the real provider adapters over HTTP.

A cassette never holds request or response headers (except the response content type)
nor query strings. ``Cassette.save`` also refuses to write text that contains a secret
of the run or something that looks like a credential or a home folder.
"""

from __future__ import annotations

import codecs
import contextlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, cast

import aiohttp
from aiohttp import web

from orlandodorival.lm_chat.domain.values import JsonValue, parse_json_object

from . import EVALS_DIR

CASSETTE_DIR = EVALS_DIR / "cassettes"
FORMAT_VERSION = 2
NOT_CONNECTED = "evals proxy: no connection to the server"
DROPPED = "evals proxy: the server closed the connection without an answer"
_MAX_BODY = 32 * 1024 * 1024
_NOT_FORWARDED = frozenset(
    {"host", "content-length", "accept-encoding", "connection", "transfer-encoding", "user-agent"}
)
# Response headers that the adapter reads. They are passed on, not recorded.
_RETRY_HEADERS = ("Retry-After", "x-should-retry")
_LEAKS = re.compile(
    r"authorization\W{1,4}(?:bearer|basic)|x-api-key|x-goog-api-key|bearer\s+[a-z0-9._-]{8}|\bsk-[a-z0-9_-]{8}|AIza[\w-]{10}|nvapi-"
    r"|[\\/]Users[\\/]+\w|/home/\w",
    re.IGNORECASE,
)
# As made by ``_id_prefix`` in the OpenAI-compatible and Gemini adapters.
_GENERATED_ID = re.compile(r"(?:gemini_)?call_[0-9a-f]{12}_\d+")
_ID_KEYS = frozenset({"id", "tool_call_id"})
_CACHE_MARK = ("cache_control", {"type": "ephemeral"})
# USD names an anonymous layer by its memory address, which differs in every process.
_ANONYMOUS_LAYER = re.compile(r"\banon:(?:0x)?[0-9a-f]+", re.IGNORECASE)


class CassetteError(ValueError):
    """A cassette cannot be read, or must not be written."""


def count_leaks(text: str) -> int:
    """How many credential-like or home-folder strings ``text`` holds. Never returns them."""
    return len(_LEAKS.findall(text))


def whole_text(text: str) -> str:
    """``text`` that can be written as UTF-8: split emoji joined, and halves replaced by U+FFFD.

    A server can send the two JSON escapes of one emoji in two events, or only the first one.
    """
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def write_whole(path: Path, text: str) -> None:
    """Write ``text`` as UTF-8, or leave what was at ``path``: never an empty or half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(whole_text(text), encoding="utf-8", newline="\n")
    temporary.replace(path)


def holds_private_data(texts: Iterable[str], secrets: Iterable[str]) -> bool:
    """Whether a text holds one of ``secrets``, or something shaped like a credential or home folder."""
    known = [secret for secret in secrets if secret]
    return any(count_leaks(text) or any(secret in text for secret in known) for text in texts)


def reassemble(stream: str) -> list[str]:
    """The strings that an SSE stream delivers in pieces, each one joined.

    Works for any protocol: strings at the same place of successive JSON events (such as
    ``choices.0.delta.content``) are pieces of one text.
    """
    texts: dict[str, list[str]] = {}

    def collect(value: object, place: str) -> None:
        if isinstance(value, str):
            texts.setdefault(place, []).append(value)
        elif isinstance(value, dict):
            for key, item in cast("dict[str, object]", value).items():
                collect(item, f"{place}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(cast("list[object]", value)):
                collect(item, f"{place}.{index}")

    for line in stream.splitlines():
        if line.startswith("data:"):
            with contextlib.suppress(ValueError):  # "[DONE]" and the like
                collect(json.loads(line.removeprefix("data:")), "")
    return ["".join(pieces) for pieces in texts.values()]


def stable_ids(request: JsonValue) -> JsonValue:
    """``request`` without what differs in every run: made-up tool-call ids and layer addresses.

    A server that sends no id gets a random one from the adapter, different in each run. These
    are numbered in order of appearance, which keeps which result belongs to which call. Ids of
    the server stay as they are. The address in the name of an anonymous layer is replaced
    wherever it appears, because a recorded answer may repeat the one of its own run. Where the
    adapter marks what the provider may cache is left out too: the model does not read it, and the
    documentation says that its answer is the same without it
    (https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Everything else counts.
    """
    numbers: dict[str, str] = {}

    def clean(value: JsonValue, key: str = "") -> JsonValue:
        if isinstance(value, dict):
            return {name: clean(item, name) for name, item in value.items() if (name, item) != _CACHE_MARK}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, str) and key in _ID_KEYS and _GENERATED_ID.fullmatch(value):
            return numbers.setdefault(value, f"generated-{len(numbers)}")
        if isinstance(value, str):
            return _ANONYMOUS_LAYER.sub("anon:address", whole_text(value))  # the recording was cleaned
        return value

    return clean(request)


def _is_error(stream: str) -> bool:
    """Whether an event of an SSE stream is an error object, in any of the protocols."""
    for line in stream.splitlines():
        if line.startswith("data:"):
            with contextlib.suppress(ValueError):
                event: object = json.loads(line.removeprefix("data:"))
                if isinstance(event, dict) and cast("dict[str, object]", event).get("error"):
                    return True
    return False


def model_slug(model: str) -> str:
    """``model`` as one safe folder or file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model).strip(".-") or "model"


@dataclass(slots=True)
class Interaction:
    """One request and its response. ``chunks`` joined is the exact response text."""

    path: str
    request: JsonValue
    status: int = 0
    content_type: str = ""
    chunks: list[str] = field(default_factory=lambda: [])
    ttft_ms: float | None = None
    total_ms: float = 0.0


@dataclass(slots=True)
class Cassette:
    """All HTTP exchanges of one scenario run against one model."""

    provider: str
    model: str
    scenario: str
    repeat: int
    recorded_on: str
    kind: str
    base_url: str
    max_output_tokens: int
    passed: bool
    interactions: list[Interaction]
    run_id: str  # the live run that recorded it
    run_repeats: int  # how many repeats that run planned
    run_scenarios: list[str] = field(default_factory=lambda: [])  # what it planned; empty: unknown

    def answered(self) -> list[Interaction]:
        """The exchanges with an answer: not the requests that the server refused or failed.

        The OpenAI-compatible adapter sends a refused request again without the usage option,
        and the agent sends one again after a temporary error, which can also come inside a
        200 stream. The metrics count only the answer.
        """
        return [
            i for i in self.interactions if i.status in range(200, 300) and not _is_error("".join(i.chunks))
        ]

    def location(self, root: Path = CASSETTE_DIR) -> Path:
        """``<root>/<provider>/<model>/<scenario>.<repeat>.json``."""
        return root / self.provider / model_slug(self.model) / f"{self.scenario}.{self.repeat}.json"

    def save(self, root: Path = CASSETTE_DIR, secrets: Sequence[str] = ()) -> Path:
        """Write the cassette and return its path.

        Raises:
            CassetteError: the text holds a secret, or looks like it does. Nothing is written.
        """
        text = whole_text(
            json.dumps({"format": FORMAT_VERSION, **asdict(self)}, indent=1, ensure_ascii=False)
        )
        if holds_private_data((text, *self.streams()), secrets):
            raise CassetteError(f"{self.scenario}: the recording may hold private data; not written")
        path = self.location(root)
        write_whole(path, text + "\n")
        return path

    def streams(self) -> list[str]:
        """The response texts, raw and put together, where a secret split in pieces is whole again."""
        raw = ["".join(i.chunks) for i in self.interactions]
        return [*raw, *(text for stream in raw for text in reassemble(stream))]

    @classmethod
    def load(cls, path: Path, root: Path = CASSETTE_DIR) -> Cassette:
        """Read a cassette file. An error names it by its path from ``root``.

        Raises:
            CassetteError: the file is not a cassette of this format.
        """
        try:
            data = cast("dict[str, Any]", parse_json_object(path.read_text(encoding="utf-8")))
            if data.pop("format") != FORMAT_VERSION:
                raise ValueError("unknown format version")
            interactions = [Interaction(**item) for item in data.pop("interactions")]
            return cls(**data, interactions=interactions)
        except (ValueError, TypeError, KeyError) as exc:
            name = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
            raise CassetteError(f"{name}: not a valid cassette: {exc}") from exc


class LocalServer:
    """An aiohttp server on a free port of 127.0.0.1, as an async context manager."""

    def __init__(self) -> None:
        self._runner: web.AppRunner | None = None
        self.base_url = ""

    async def __aenter__(self) -> None:
        app = web.Application(client_max_size=_MAX_BODY)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", 0).start()
        host, port = self._runner.addresses[0][:2]
        self.base_url = f"http://{host}:{port}"

    async def __aexit__(
        self, _type: type[BaseException] | None, _value: BaseException | None, _tb: TracebackType | None
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        """Answer one request."""
        raise NotImplementedError


class RecordingProxy(LocalServer):
    """Forwards requests to ``upstream`` and records them in ``interactions``.

    Auth headers pass through this process only, over loopback, and are not kept.
    ``lost`` names the error when the connection to ``upstream`` failed or was dropped.
    """

    def __init__(self, upstream: str) -> None:
        super().__init__()
        self._upstream = upstream.rstrip("/")
        self.interactions: list[Interaction] = []
        self.lost = ""

    async def handle(self, request: web.Request) -> web.StreamResponse:
        """Forward one request, streaming the answer back while recording it."""
        raw = await request.read()
        interaction = Interaction(request.path, json.loads(raw) if raw else None)
        self.interactions.append(interaction)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _NOT_FORWARDED}
        headers["Accept-Encoding"] = "identity"
        url = f"{self._upstream}{request.path_qs}"
        timeout = aiohttp.ClientTimeout(total=None)  # the adapter in front of the proxy owns the timeouts
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                upstream = await session.request(
                    request.method, url, data=raw, headers=headers, allow_redirects=False
                )
            except aiohttp.ClientConnectionError as exc:
                self.lost = type(exc).__name__
                # Only a refused connection proves that the server never saw the request.
                refused = isinstance(exc, aiohttp.ClientConnectorError)
                interaction.status = 502
                message = f"{NOT_CONNECTED if refused else DROPPED}: {self.lost}"
                return web.json_response({"error": {"message": message}}, status=502)
            async with upstream:
                return await self._relay(request, upstream, interaction)

    async def _relay(
        self, request: web.Request, upstream: aiohttp.ClientResponse, interaction: Interaction
    ) -> web.StreamResponse:
        interaction.status = upstream.status
        interaction.content_type = upstream.content_type
        answered = {name: upstream.headers[name] for name in _RETRY_HEADERS if name in upstream.headers}
        response = web.StreamResponse(
            status=upstream.status, headers={"Content-Type": upstream.content_type, **answered}
        )
        await response.prepare(request)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            try:  # around the read alone: a failed write is the adapter hanging up, not the server
                chunk = await upstream.content.readany()
            except (aiohttp.ClientError, OSError) as exc:
                self.lost = type(exc).__name__
                if request.transport is not None:
                    request.transport.abort()  # a clean end could pass for a whole answer
                return response
            if not chunk:
                return response
            interaction.chunks.append(decoder.decode(chunk))  # recorded before it is delivered
            await response.write(chunk)


class ReplayServer(LocalServer):
    """Serves recorded interactions in order.

    ``problems`` lists requests beyond the recording or to another path. ``stale`` counts
    requests whose body differs from the recorded one: the prompt, a tool or the stage
    changed since the recording, so the recorded answers may no longer fit.
    """

    def __init__(self, interactions: Sequence[Interaction]) -> None:
        super().__init__()
        self._interactions = tuple(interactions)
        self.served = 0
        self.stale = 0
        self.problems: list[str] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        """Serve the next recorded response."""
        index = self.served
        self.served += 1
        raw = await request.read()
        if index >= len(self._interactions):
            self.problems.append(f"request {index}: not in the recording")
            return web.json_response({"error": {"message": "cassette exhausted"}}, status=500)
        recorded = self._interactions[index]
        if request.path != recorded.path:
            self.problems.append(f"request {index}: path differs from the recording")
        if stable_ids(json.loads(raw) if raw else None) != stable_ids(recorded.request):
            self.stale += 1
        response = web.StreamResponse(
            status=recorded.status, headers={"Content-Type": recorded.content_type or "text/event-stream"}
        )
        await response.prepare(request)
        for chunk in recorded.chunks:
            await response.write(chunk.encode())
        return response
