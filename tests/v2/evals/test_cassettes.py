# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Record and replay over real HTTP on loopback, and the scan of committed cassettes.

The upstream here is a scripted local server. Its recordings go to a temporary folder:
only recordings of real models belong in ``evals/cassettes``.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from evals.cassette import (
    CASSETTE_DIR,
    Cassette,
    CassetteError,
    Interaction,
    RecordingProxy,
    ReplayServer,
    count_leaks,
    model_slug,
    stable_ids,
)
from evals.pricing import FREE, CostBudget, Price
from evals.report import RunInfo, write_reports
from evals.runner import (
    CUT_ANSWER,
    WITHHELD,
    ScenarioResult,
    Status,
    Target,
    find_cassettes,
    local_adapter,
    replay,
    run_live,
)
from evals.scenario import load_scenarios
from orlandodorival.lm_chat.agent import _retry
from orlandodorival.lm_chat.domain import JsonObject, JsonValue, Message, ProviderErrorKind, StreamError
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.presets import create_provider

from ..providers.fake_server import SENTINEL_KEY, FakeServer, Script, collect, sse, terminal_of
from .helpers import BLUE, written

TODAY = date(2026, 12, 21)
CHAT = "/v1/chat/completions"
MODEL = "vendor/model:1"


@pytest.fixture
async def upstream() -> AsyncIterator[FakeServer]:
    server = FakeServer()
    await server.start()
    yield server
    await server.stop()


def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    return sse({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def answer(text: str) -> list[bytes]:
    return [chunk({"content": text}), chunk({}, "stop"), sse("[DONE]")]


def move_call() -> list[bytes]:
    ops = [{"action": "set_transform", "path": BLUE, "translate": [2, 0.5, 1.2]}]
    function = {"name": "apply_scene_ops", "arguments": json.dumps({"ops": ops})}
    call = {"index": 0, "id": "c1", "type": "function", "function": function}
    return [chunk({"tool_calls": [call]}), chunk({}, "tool_calls"), sse("[DONE]")]


class SequenceServer(FakeServer):
    """A ``FakeServer`` that answers each chat request with the next stream."""

    def __init__(self, *streams: list[bytes]) -> None:
        super().__init__()
        self.streams = list(streams)

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        self.script("POST", CHAT, Script(chunks=self.streams.pop(0)))
        return await super()._handle(request)


def target(server: FakeServer, provider: str = "lm_studio") -> Target:
    return Target(provider, MODEL, ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url, SENTINEL_KEY))


async def record(
    folder: Path | None, *streams: list[bytes], budget: CostBudget | None = None, repeat: int = 1
) -> tuple[list[ScenarioResult], SequenceServer]:
    """Run ``single_edit`` live against a scripted upstream."""
    server = SequenceServer(*streams)
    await server.start()
    try:
        results = await run_live(
            target(server),
            load_scenarios(["single_edit"]),
            repeat=repeat,
            budget=budget or CostBudget(FREE, 1),
            today=TODAY,
            cassettes=folder,
        )
    finally:
        await server.stop()
    return results, server


# --------------------------------------------------------------------------- round trip


async def test_a_recorded_run_replays_offline_with_the_same_result(tmp_path: Path) -> None:
    (live,), server = await record(tmp_path, move_call(), answer("Moved."))
    assert (live.status, live.reasons, live.notes) == (Status.PASS, [], [])
    assert server.requests[0].headers["Authorization"] == f"Bearer {SENTINEL_KEY}"

    (cassette,) = find_cassettes(tmp_path)  # the upstream is down from here on
    assert cassette.location(tmp_path) == tmp_path / "lm_studio/vendor--model--1/single_edit.1.json"
    again = await replay(cassette)
    assert (again.status, again.notes, again.answer) == (Status.PASS, [], "Moved.")
    assert again.requests == live.requests  # latencies as recorded
    assert again.tools_called == live.tools_called == ["apply_scene_ops"]


async def test_a_cassette_holds_no_key_no_headers_and_no_local_path(tmp_path: Path) -> None:
    await record(tmp_path, move_call(), answer("Moved."))
    (text,) = written(tmp_path)
    assert SENTINEL_KEY not in text
    assert "headers" not in text
    assert "root_layer: gemini_industrial_cell.usda" in text
    assert count_leaks(text) == 0


async def test_a_failed_scenario_is_recorded_as_failed(tmp_path: Path) -> None:
    (live,), _ = await record(tmp_path, answer("Done."))
    (cassette,) = find_cassettes(tmp_path)
    assert (live.status, cassette.passed) == (Status.FAIL, False)
    assert (await replay(cassette)).notes == []


async def test_replay_reports_a_changed_request_and_a_changed_score(tmp_path: Path) -> None:
    await record(tmp_path, move_call(), answer("Moved."))
    (cassette,) = find_cassettes(tmp_path)
    assert isinstance(cassette.interactions[0].request, dict)
    cassette.interactions[0].request["model"] = "another"
    cassette.passed = False
    result = await replay(cassette)
    assert result.stale_requests == 1
    assert result.notes == ["recorded as fail, replayed as pass"]


async def test_a_change_after_the_first_request_makes_a_recording_stale(tmp_path: Path) -> None:
    """A tool result, or an error text of the loop, is only in the later requests."""
    await record(tmp_path, move_call(), answer("Moved."))
    (cassette,) = find_cassettes(tmp_path)
    _first, second = cassette.interactions
    request: Any = second.request
    assert request["messages"][-1]["role"] == "tool"
    request["messages"][-1]["content"] += " One more word."
    result = await replay(cassette)
    assert (result.status, result.notes, result.stale_requests) == (Status.PASS, [], 1)


async def test_ids_made_up_by_the_adapter_do_not_make_a_recording_stale(tmp_path: Path) -> None:
    call = json.loads(move_call()[0].decode().removeprefix("data: "))
    del call["choices"][0]["delta"]["tool_calls"][0]["id"]  # as some local servers do
    await record(tmp_path, [sse(call), *move_call()[1:]], answer("Moved."))
    (cassette,) = find_cassettes(tmp_path)
    assert re.search(r'"tool_call_id": "call_[0-9a-f]{12}_0"', written(tmp_path)[0])
    result = await replay(cassette)
    assert (result.status, result.stale_requests) == (Status.PASS, 0)


async def test_the_address_of_an_anonymous_layer_does_not_make_a_recording_stale(tmp_path: Path) -> None:
    function = {"name": "get_layer_stack", "arguments": "{}"}
    call = {"index": 0, "id": "c1", "type": "function", "function": function}
    layers = [chunk({"tool_calls": [call]}), chunk({}, "tool_calls"), sse("[DONE]")]
    await record(tmp_path, layers, move_call(), answer("Moved."))
    (cassette,) = find_cassettes(tmp_path)
    for interaction in cassette.interactions[1:]:  # as another process would have sent them
        text, count = re.subn(r"anon:[0-9A-Fx]+", "anon:00000123456789AB", json.dumps(interaction.request))
        assert count > 0
        interaction.request = json.loads(text)
    assert (await replay(cassette)).stale_requests == 0
    assert stable_ids(["anon:0A1B:session"]) != stable_ids(["anon:0A1B:other"])


async def test_split_and_half_emoji_are_recorded_and_reported(tmp_path: Path) -> None:
    pieces = [chunk({"content": text}) for text in ("Ok ", "\ud83d", "\ude00", " half ", "\ud83d")]
    (live,), _server = await record(tmp_path / "c", [*pieces, *move_call()], [*pieces, *answer(".")])
    assert (live.status, live.notes) == (Status.PASS, [])
    (cassette,) = find_cassettes(tmp_path / "c")
    result = await replay(cassette)
    assert (result.status, result.notes, result.stale_requests) == (Status.PASS, [], 0)
    info = RunInfo("live", "lm_studio", MODEL, "2026-12-21", "c", 1, 1.0, 9, 1)
    report = write_reports(info, [live], tmp_path / "r").with_suffix(".json")
    assert "Ok \U0001f600 half \ufffd." in report.read_text(encoding="utf-8")


def test_a_failed_write_leaves_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = SAMPLE.save(tmp_path)
    before = path.read_text(encoding="utf-8")

    def full(self: Path, *_args: object, **_kwargs: object) -> int:
        self.touch()
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", full)
    with pytest.raises(OSError, match="disk full"):
        replace(SAMPLE, passed=False).save(tmp_path)
    assert path.read_text(encoding="utf-8") == before
    assert len(find_cassettes(tmp_path)) == 1  # the half-written file is not taken for a recording


def test_only_made_up_ids_are_normalised_and_links_are_kept() -> None:
    def request(first: str, second: str, answered: str) -> JsonObject:
        calls: list[JsonValue] = [{"id": first}, {"id": second}]
        return {"messages": [{"tool_calls": calls}, {"tool_call_id": answered, "content": first}]}

    a, b, c, d = (f"call_{digit * 12}_0" for digit in "abcd")
    one, same = request(a, b, a), request(c, d, c)
    one["messages"][1]["content"] = same["messages"][1]["content"] = "x"  # pyright: ignore
    assert stable_ids(one) == stable_ids(same)
    assert stable_ids(request(a, b, a)) != stable_ids(request(a, b, b))  # answers the other call
    assert stable_ids(request(a, b, a)) != stable_ids(request(c, d, c))  # a text is not an id
    assert stable_ids(request("call_server1", b, b)) != stable_ids(request("call_server2", b, b))
    assert stable_ids({"id": f"gemini_{a}"}) == {"id": "generated-0"}


def test_only_the_mark_for_the_cache_is_left_out_of_the_comparison() -> None:
    mark: JsonObject = {"type": "ephemeral"}
    old: JsonObject = {"system": [{"text": "s", "cache_control": mark}], "messages": [{"content": "q"}]}
    new: JsonObject = {"system": [{"text": "s"}], "messages": [{"content": "q"}], "cache_control": mark}
    assert stable_ids(old) == stable_ids(new)
    assert stable_ids(old) != stable_ids({**new, "messages": [{"content": "q "}]})
    assert stable_ids(old) != stable_ids({**new, "tool_choice": {"type": "none"}})
    assert stable_ids(old) != stable_ids({**new, "cache_control": "a tool argument"})


async def test_replay_reports_too_few_and_too_many_recorded_requests(tmp_path: Path) -> None:
    await record(tmp_path, move_call(), answer("Moved."))
    (cassette,) = find_cassettes(tmp_path)
    second = cassette.interactions.pop()
    short = await replay(cassette)
    assert short.status is Status.ERROR
    assert "request 1: not in the recording" in short.notes
    cassette.interactions += [second, second]
    assert (await replay(cassette)).notes == ["only 2 of 3 requests were replayed"]


async def test_provider_errors_are_not_recorded_and_a_bad_key_stops_the_run(
    tmp_path: Path, upstream: FakeServer
) -> None:
    upstream.script("POST", CHAT, Script(status=401, body='{"error": {"message": "bad key"}}'))
    scenarios = load_scenarios(["single_edit", "ambiguous_request"])
    results = await run_live(
        target(upstream), scenarios, repeat=1, budget=CostBudget(FREE, 1), today=TODAY, cassettes=tmp_path
    )
    assert [r.status for r in results] == [Status.ERROR]
    assert results[0].auth_failed
    assert find_cassettes(tmp_path) == []


@pytest.mark.parametrize(
    ("delta", "reason"),
    [
        (
            {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}},
            "refusal: the model declined this request (cyber)",
        ),
        (
            {"stop_reason": "max_tokens"},
            "output_limit: the response reached the output token limit (max_tokens) before any answer; "
            "thinking counts too",
        ),
    ],
)
async def test_a_refusal_fails_the_scenario_and_the_run_stays_complete(
    tmp_path: Path, upstream: FakeServer, delta: JsonObject, reason: str
) -> None:
    start: JsonObject = {"type": "message_start", "message": {"usage": {"input_tokens": 9}}}
    stop: JsonObject = {"type": "message_delta", "delta": delta, "usage": {"output_tokens": 2}}
    chunks = [sse(start), sse(stop), sse({"type": "message_stop"})]
    upstream.script("POST", "/v1/messages", Script(chunks=chunks))
    config = ProviderConfig(ProviderKind.ANTHROPIC, upstream.base_url, SENTINEL_KEY)
    results = await run_live(
        Target("anthropic", "claude-haiku-5-5", config),
        load_scenarios(["single_edit", "ambiguous_request"]),
        repeat=1,
        budget=CostBudget(FREE, 1),
        today=TODAY,
        cassettes=tmp_path,
    )
    assert [(r.status, r.reasons) for r in results] == [(Status.FAIL, [reason])] * 2
    assert [(m.input_tokens, m.output_tokens) for m in results[0].requests] == [(9, 2)]
    for cassette in find_cassettes(tmp_path):
        again = await replay(cassette)
        assert (again.status, again.reasons, again.notes) == (Status.FAIL, [reason], [])


async def test_the_cost_cap_aborts_the_run(tmp_path: Path) -> None:
    budget = CostBudget(Price(1_000_000, 0), 1)
    results, server = await record(tmp_path, budget=budget, repeat=3)
    assert [r.status for r in results] == [Status.ABORTED]
    assert "cost cap" in results[0].reasons[0]
    assert server.requests == []
    assert find_cassettes(tmp_path) == []


class RefusesUsage(SequenceServer):
    """Answers 400 to a request with ``stream_options``, as an old or strict server may."""

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if "stream_options" in await request.json():
            return web.json_response({"error": {"message": "unknown field stream_options"}}, status=400)
        return await super()._handle(request)


async def test_a_run_against_a_server_without_the_usage_option_is_recorded_and_replays(
    tmp_path: Path,
) -> None:
    server = RefusesUsage(move_call(), answer("Moved."))
    await server.start()
    budget = CostBudget(FREE, 1)
    try:
        (live,) = await run_live(
            target(server),
            load_scenarios(["single_edit"]),
            repeat=1,
            budget=budget,
            today=TODAY,
            cassettes=tmp_path,
        )
    finally:
        await server.stop()
    assert (live.status, len(live.requests), live.requests[0].input_tokens) == (Status.PASS, 2, None)
    (cassette,) = find_cassettes(tmp_path)
    assert [i.status for i in cassette.interactions] == [400, 200, 200]
    assert [i.total_ms for i in cassette.answered()] == [m.total_ms for m in live.requests]
    again = await replay(cassette)
    assert (again.status, again.notes, again.stale_requests) == (Status.PASS, [], 0)
    assert again.requests == live.requests


# --------------------------------------------------------------------------- temporary errors


class BusyServer(SequenceServer):
    """Answers the first request with a 429 and the second with an error inside a 200 stream."""

    def __init__(self, *streams: list[bytes], retry_after: str = "0") -> None:
        super().__init__([sse({"error": {"type": "overloaded_error", "message": "busy"}})], *streams)
        self.retry_after = retry_after

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if not self.requests:
            headers = {"Retry-After": self.retry_after}
            self.script("POST", CHAT, Script(status=429, body='{"error": {}}', headers=headers))
            return await FakeServer._handle(self, request)
        return await super()._handle(request)


async def _run_busy(server: BusyServer, folder: Path, budget: CostBudget) -> ScenarioResult:
    await server.start()
    try:
        (result,) = await run_live(
            target(server),
            load_scenarios(["single_edit"]),
            repeat=1,
            budget=budget,
            today=TODAY,
            cassettes=folder,
        )
    finally:
        await server.stop()
    return result


async def test_a_retried_request_is_charged_each_time_and_replays_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_retry, "RETRY_DELAYS_S", (0.0, 0.0))
    server = BusyServer(move_call(), answer("Moved."))
    budget = CostBudget(Price(1, 1), 1)
    live = await _run_busy(server, tmp_path, budget)
    assert (live.status, live.notes) == (Status.PASS, [])
    assert (len(server.requests), len(live.requests)) == (4, 2)
    assert live.cost_usd > sum(request.cost_usd for request in live.requests)

    monkeypatch.undo()  # the replay does not wait, whatever the delays are
    (cassette,) = find_cassettes(tmp_path)
    assert [i.status for i in cassette.interactions] == [429, 200, 200, 200]
    assert len(cassette.answered()) == 2
    again = await asyncio.wait_for(replay(cassette), 5)
    assert (again.status, again.notes, len(again.requests)) == (Status.PASS, [], 2)


async def test_the_proxy_passes_on_the_wait_that_the_server_asks_for(tmp_path: Path) -> None:
    server = BusyServer(retry_after="90")  # longer than the agent waits, so it is not sent again
    result = await _run_busy(server, tmp_path, CostBudget(FREE, 1))
    assert result.status is Status.ERROR
    assert "HTTP 429 (retry after 90 s)" in result.reasons[0]
    assert len(server.requests) == 1


# --------------------------------------------------------------------------- lost connection


class RawServer:
    """Answers each connection with the next raw bytes and closes it, as a dying server does."""

    def __init__(self, *answers: bytes) -> None:
        self.answers = list(answers)
        self.hits = 0

    async def __aenter__(self) -> ProviderConfig:
        self._server = await asyncio.start_server(self._answer, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        return ProviderConfig(ProviderKind.OPENAI_COMPAT, f"http://user:pw@127.0.0.1:{port}/v1")

    async def __aexit__(self, *_exc: object) -> None:
        self._server.close()
        await self._server.wait_closed()

    async def _answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        size = re.search(rb"content-length: (\d+)", head, re.IGNORECASE)
        await reader.readexactly(int(size[1]) if size else 0)
        self.hits += 1
        writer.write(self.answers.pop(0) if self.answers else b"")
        await writer.drain()
        writer.close()


HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n"
CHUNKED = HEAD + b"Transfer-Encoding: chunked\r\n\r\n"
HALF = chunk({"content": "Which one"})
WHOLE = HEAD + b"\r\n" + b"".join(answer("Which one?\nstatus=needs_clarification"))


def http_chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


@pytest.mark.parametrize(
    ("dying", "detail"),
    [
        (b"", "ServerDisconnectedError"),  # closed without an answer
        (CHUNKED + http_chunk(HALF), "ClientPayloadError"),  # dropped in the middle
        # Dropped after the finish marker: the product adapter alone reports this as an error too.
        (CHUNKED + http_chunk(HALF + chunk({}, "stop")), "ClientPayloadError"),
        (HEAD + b"\r\n" + HALF, "the answer ended before it was complete"),  # no length to compare with
        (CHUNKED + http_chunk(HALF) + b"0\r\n\r\n", "the answer ended before it was complete"),
    ],
)
async def test_the_run_stops_at_the_first_lost_connection_and_names_the_server(
    tmp_path: Path, dying: bytes, detail: str
) -> None:
    server = RawServer(WHOLE, dying, WHOLE)
    async with server as config:
        results = await run_live(
            Target("lm_studio", MODEL, config),
            load_scenarios(["ambiguous_request"]),
            repeat=5,
            budget=CostBudget(FREE, 1),
            today=TODAY,
            cassettes=tmp_path,
        )
    assert [r.status for r in results] == [Status.PASS, Status.ERROR]
    real = config.base_url.replace("user:pw@", "")
    assert results[1].reasons == [f"lost the connection to {real} ({detail})"]
    assert results[1].connection_lost
    assert server.hits == 2
    assert [c.repeat for c in find_cassettes(tmp_path)] == [1]


async def test_a_server_that_is_gone_stops_the_run(tmp_path: Path) -> None:
    async with RawServer() as config:
        pass
    results = await run_live(
        Target("lm_studio", MODEL, config),
        load_scenarios(["ambiguous_request", "single_edit"]),
        repeat=2,
        budget=CostBudget(FREE, 1),
        today=TODAY,
        cassettes=tmp_path,
    )
    assert [r.connection_lost for r in results] == [True]
    assert "ClientConnectorError" in results[0].reasons[0]


async def test_an_error_that_is_not_the_connection_does_not_stop_the_run(upstream: FakeServer) -> None:
    upstream.script("POST", CHAT, Script(delay_s=5))
    slow = replace(target(upstream), config=replace(target(upstream).config, request_timeout_s=0.1))
    results = await run_live(
        slow,
        load_scenarios(["ambiguous_request"]),
        repeat=2,
        budget=CostBudget(FREE, 1),
        today=TODAY,
        cassettes=None,
    )
    assert [(r.status, r.connection_lost) for r in results] == [(Status.ERROR, False)] * 2
    assert results[0].reasons == [f"provider: timeout: request to {upstream.base_url} timed out"]


@pytest.mark.parametrize("kind", list(ProviderKind))
async def test_every_adapter_words_a_cut_answer_the_same_way(kind: ProviderKind) -> None:
    async with RawServer(HEAD + b"\r\n: nothing\n\n") as config:
        provider = create_provider(replace(config, kind=kind))
        error = terminal_of(await collect(provider, ChatRequest("m", (Message.user("x"),))))
        await provider.aclose()
    assert isinstance(error, StreamError)
    assert error.message.startswith(CUT_ANSWER)


async def test_recording_can_be_turned_off(tmp_path: Path) -> None:
    results, _ = await record(None, answer("a"), answer("b"), repeat=2)
    assert [r.repeat for r in results] == [1, 2]
    assert written(tmp_path) == []


# --------------------------------------------------------------------------- proxy and server


@pytest.mark.parametrize(
    ("real_url", "field"),
    [("https://api.openai.com/v1", "max_completion_tokens"), ("http://localhost:1234/v1", "max_tokens")],
)
async def test_the_request_dialect_is_the_one_of_the_real_server(
    upstream: FakeServer, real_url: str, field: str
) -> None:
    upstream.script("POST", CHAT, Script(chunks=answer("hi")))
    proxy = RecordingProxy(upstream.base_url)
    async with proxy:
        provider = local_adapter(real_url)(ProviderConfig(ProviderKind.OPENAI_COMPAT, proxy.base_url))
        await collect(provider, ChatRequest("m", (Message.user("x"),), max_output_tokens=5))
        await provider.aclose()
    (interaction,) = proxy.interactions
    assert isinstance(interaction.request, dict)
    assert interaction.request[field] == 5
    assert interaction.request["stream_options"] == {"include_usage": True}
    assert upstream.requests[0].body == interaction.request


async def test_split_characters_survive_and_queries_are_not_recorded(upstream: FakeServer) -> None:
    raw = sse(json.dumps({"choices": [{"index": 0, "delta": {"content": "año"}}]}, ensure_ascii=False))
    cut = raw.index("ñ".encode()) + 1
    upstream.script("POST", CHAT, Script(chunks=[raw[:cut], 0.05, raw[cut:], *answer("")[1:]]))
    proxy = RecordingProxy(upstream.base_url)
    async with proxy:
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, proxy.base_url)
        provider = local_adapter("http://x/v1")(config)
        await collect(provider, ChatRequest("m", (Message.user("x"),)))
        await provider.aclose()
    (interaction,) = proxy.interactions
    assert "año" in "".join(interaction.chunks)
    assert interaction.path == "/chat/completions"


async def test_an_unreachable_upstream_is_a_provider_error() -> None:
    proxy = RecordingProxy("http://127.0.0.1:9/v1")
    async with proxy:
        provider = local_adapter("http://x/v1")(ProviderConfig(ProviderKind.OPENAI_COMPAT, proxy.base_url))
        terminal = terminal_of(await collect(provider, ChatRequest("m", (Message.user("x"),))))
        await provider.aclose()
    assert isinstance(terminal, StreamError)
    assert terminal.kind is ProviderErrorKind.SERVER


async def test_anthropic_goes_through_the_proxy_with_its_own_adapter(upstream: FakeServer) -> None:
    upstream.script("POST", "/v1/messages", Script(status=400, body="{}"))
    proxy = RecordingProxy(upstream.base_url)
    async with proxy:
        config = ProviderConfig(ProviderKind.ANTHROPIC, proxy.base_url, SENTINEL_KEY)
        provider = local_adapter(upstream.base_url)(config)
        await collect(provider, ChatRequest("m", (Message.user("x"),), max_output_tokens=5))
        await provider.aclose()
    assert [(i.path, i.status) for i in proxy.interactions] == [("/messages", 400)]


async def test_replay_reports_a_different_path() -> None:
    server = ReplayServer([Interaction("/messages", None, 200, "text/event-stream", ["data: [DONE]\n\n"])])
    async with server:
        provider = local_adapter("http://x/v1")(ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url))
        await collect(provider, ChatRequest("m", (Message.user("x"),)))
        await provider.aclose()
    assert "request 0: path differs from the recording" in server.problems


# --------------------------------------------------------------------------- files

SAMPLE = Cassette(
    "openai",
    "m",
    "single_edit",
    1,
    "2026-12-21",
    "openai_compat",
    "https://api.openai.com/v1",
    9,
    True,
    [],
    "run",
    1,
)


@pytest.mark.parametrize(
    "chunks",
    [
        ["Authorization: Bearer abc"],
        ['{"x-api-key": "1"}'],
        ["sk-", "abcdefgh1234"],  # split between two chunks
        ["AIzaSyA1234567890"],
        ["nvapi-1"],
        [r"C:\Users\someone\stage.usda"],
        ["/home/someone/stage.usda"],
        ["my private ", "value"],  # the run's own secret, with no known shape
    ],
)
def test_private_data_is_never_written(tmp_path: Path, chunks: list[str]) -> None:
    cassette = replace(SAMPLE, interactions=[Interaction("/x", None, 200, "", chunks)])
    with pytest.raises(CassetteError, match="not written"):
        cassette.save(tmp_path, secrets=("", "my private value"))
    assert written(tmp_path) == []


@pytest.mark.parametrize(
    "events",
    [
        [{"choices": [{"delta": {"content": piece}}]} for piece in ("key: my-pri", "vate-value")],
        [{"delta": {"type": "text_delta", "text": piece}} for piece in ("my-pri", "vate-value")],
        [{"delta": {"partial_json": piece}} for piece in ('{"a": "my-pri', 'vate-value"}')],
        [{"candidates": [{"content": {"parts": [{"text": p}]}}]} for p in ("my-pri", "vate-value")],
        [{"choices": [{"delta": {"content": piece}}]} for piece in ("sk-ab", "cdefgh1234")],
    ],
)
def test_a_key_split_over_two_deltas_is_never_written(tmp_path: Path, events: list[JsonObject]) -> None:
    chunks = [sse(event).decode() for event in events]
    cassette = replace(SAMPLE, interactions=[Interaction("/x", None, 200, "", chunks)])
    with pytest.raises(CassetteError, match="not written"):
        cassette.save(tmp_path, secrets=("my-private-value",))
    assert written(tmp_path) == []


async def test_a_server_that_echoes_the_key_in_pieces_is_not_recorded(tmp_path: Path) -> None:
    pieces = [chunk({"content": SENTINEL_KEY[:9]}), chunk({"content": SENTINEL_KEY[9:]})]
    (result,), _ = await record(tmp_path, move_call(), [*pieces, *answer("")[1:]])
    assert (result.status, result.answer) == (Status.PASS, WITHHELD)
    assert "not written" in result.notes[0]
    assert "withheld" in result.notes[1]
    assert written(tmp_path) == []


async def test_a_stream_with_only_done_is_an_error_and_not_a_failure(tmp_path: Path) -> None:
    (result,), _ = await record(tmp_path, [sse("[DONE]")])
    assert result.status is Status.ERROR
    assert written(tmp_path) == []


async def test_a_recording_that_cannot_be_written_does_not_lose_the_result(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("", encoding="utf-8")
    (result,), _ = await record(blocked, move_call(), answer("Moved."))
    assert result.status is Status.PASS
    assert "the recording was not written" in result.notes[0]


def test_ordinary_text_is_not_a_leak() -> None:
    assert count_leaks("The task-based approach needs your authorization. Users / home. ask-me") == 0


def test_broken_cassettes_are_errors(tmp_path: Path) -> None:
    path = SAMPLE.save(tmp_path)
    assert Cassette.load(path) == SAMPLE
    for text in ("[]", "{}", '{"format": 2}', '{"format": 1, "interactions": []}'):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CassetteError, match=r"^single_edit\.1\.json: not a valid cassette"):
            Cassette.load(path)
        with pytest.raises(CassetteError, match=r"^openai/m/single_edit\.1\.json: not a valid cassette"):
            find_cassettes(tmp_path)


def test_cassette_filters_and_slugs(tmp_path: Path) -> None:
    SAMPLE.save(tmp_path)
    replace(SAMPLE, provider="gemini", scenario="other").save(tmp_path)
    assert len(find_cassettes(tmp_path)) == 2
    assert [c.scenario for c in find_cassettes(tmp_path, provider="gemini")] == ["other"]
    assert find_cassettes(tmp_path, model="z") == []
    assert [c.provider for c in find_cassettes(tmp_path, scenarios=["single_edit"])] == ["openai"]
    assert model_slug("../..") == "model"


def test_committed_cassettes_hold_no_credentials() -> None:
    """Scans every committed cassette; passes on an empty folder, before the first live run."""
    for cassette in find_cassettes(CASSETTE_DIR):
        texts = [cassette.location().read_text(encoding="utf-8"), *cassette.streams()]
        assert sum(count_leaks(text) for text in texts) == 0, cassette.location().name


@pytest.mark.parametrize(
    "place",
    ["single_edit.1.json", "openai/single_edit.1.json", "openai/m/old/x.json", "openai/m/other.1.json"],
)
def test_a_cassette_in_the_wrong_place_is_an_error(tmp_path: Path, place: str) -> None:
    text = SAMPLE.save(tmp_path / "source").read_text(encoding="utf-8")
    path = tmp_path / "c" / place
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CassetteError, match=f"{place} should be openai/m/single_edit.1.json"):
        find_cassettes(tmp_path / "c", provider="gemini")  # a filter does not hide it
