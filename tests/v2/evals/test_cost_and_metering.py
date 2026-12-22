# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Prices, the cost cap, and what the metering wrapper measures and sends."""

from __future__ import annotations

import json
import math
from collections.abc import AsyncGenerator, Callable, Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from evals.cassette import NOT_CONNECTED, RecordingProxy
from evals.metering import (
    COST_CAP_MESSAGE,
    EMPTY_ANSWER_MESSAGE,
    MeteredProvider,
    estimate_tokens,
    path_scrubber,
)
from evals.pricing import FREE, PRICES_PATH, CostBudget, Price, PriceError, find_price
from evals.runner import local_adapter
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    Message,
    ProviderErrorKind,
    ReasoningBlock,
    StreamError,
    TextDelta,
    ToolCall,
    ToolEffect,
    ToolResult,
    ToolSpec,
    Usage,
)
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind

from ..agent.fakes import FakeProvider, Script, error_round, text_round
from ..providers.fake_server import collect

DOLLAR_PER_TOKEN = Price(1_000_000, 1_000_000)
REQUEST = ChatRequest("m", (Message.system("abc"), Message.user("def")))


def clock(*times: float) -> Callable[[], float]:
    values: Iterator[float] = iter(times)
    return lambda: next(values)


def metered(
    budget: CostBudget, *scripts: Script, max_output: int = 10
) -> tuple[MeteredProvider, FakeProvider]:
    inner = FakeProvider(*scripts)
    return MeteredProvider(inner, budget, max_output_tokens=max_output, scrub=str), inner


def answer(usage: Usage | None) -> Script:
    return [TextDelta("hi"), Done(Message.assistant("hi"), FinishReason.STOP, usage)]


# --------------------------------------------------------------------------- prices


def test_every_price_has_a_source_and_a_date() -> None:
    for entry in json.loads(PRICES_PATH.read_text(encoding="utf-8"))["models"]:
        assert entry["source"].startswith("https://")
        assert date.fromisoformat(entry["checked_on"])
        assert entry["output"] >= entry["input"] > 0


def test_price_lookup_follows_the_dates() -> None:
    assert find_price("gemini", "gemini-3.8-flash", date(2026, 12, 31)).input == 0.75
    assert find_price("gemini", "gemini-3.8-flash", date(2027, 1, 1)).input == 1.5
    assert find_price("lm_studio", "anything", date(2026, 12, 21)) is FREE
    with pytest.raises(PriceError, match="no price for openai/gpt-unknown"):
        find_price("openai", "gpt-unknown", date(2026, 12, 21))


def test_long_prompts_use_the_long_tier() -> None:
    price = find_price("anthropic", "claude-haiku-5-5", date(2026, 12, 21))
    assert price.cost(100_000, 1_000_000) == pytest.approx(0.01 + 0.5)
    assert price.cost(100_001, 1_000_000) == pytest.approx(0.0500005 + 2.5)
    luna = find_price("openai", "gpt-6-luna", date(2026, 12, 21))
    assert luna.cost(272_000, 1_000_000) == pytest.approx(0.0272 + 0.5)
    assert luna.cost(272_001, 1_000_000) == pytest.approx(0.0544002 + 0.75)


def test_cached_tokens_have_their_own_price() -> None:
    day, million = date(2026, 12, 21), 1_000_000
    opus = find_price("anthropic", "claude-opus-5-6", day)
    assert opus.cost(3 * million, million, million, million) == pytest.approx(4 + 0.2 + 5 + 20)
    sonnet = find_price("anthropic", "claude-sonnet-5-6", day)
    assert sonnet.cost(3 * million, million, million, million) == pytest.approx(2 + 0.1 + 2.5 + 10)
    # Cached tokens count for the length of the prompt, which sets Haiku's tier.
    haiku = find_price("anthropic", "claude-haiku-5-5", day)
    assert haiku.cost(100_000, 0, 90_000, 10_000) == pytest.approx(0.0009 + 0.00125)
    assert haiku.cost(100_001, 0, 90_000, 10_001) == pytest.approx(0.0045 + 0.006250625)
    # No cache price: a write is charged high, not at the input rate.
    assert Price(1, 1).cost(million, 0, 0, million) == 2


def test_the_prompt_estimate_is_above_what_any_tokenizer_gives() -> None:
    call = ToolCall("toolu_1", "get", '{"path": "/World/\u00e1"}')
    request = ChatRequest(
        "m",
        (
            Message.user("\u6f22" * 100),
            Message.assistant(tool_calls=(call,), reasoning=(ReasoningBlock("", "short"),)),
            Message.tool(ToolResult("toolu_1", "get", "0123456789" * 50)),
        ),
    )
    assert estimate_tokens(request) > 300 + 500 + 286
    # Thinking is billed in full, and only the output that was reported tells its length.
    assert estimate_tokens(request, 4000) == estimate_tokens(request) + 4000
    # The final request of a turn still pays for the tools that it declares as closed.
    tool = ToolSpec("get", "d" * 900, '{"type": "object"}', ToolEffect.READ)
    closed = replace(request, closed_tools=(tool,))
    assert estimate_tokens(closed) == estimate_tokens(replace(request, tools=(tool,)))
    assert estimate_tokens(closed) > estimate_tokens(request) + 900
    assert estimate_tokens(replace(request, closing_note="n" * 300)) > estimate_tokens(request) + 300


def test_budget_refuses_the_worst_case_and_stays_exceeded() -> None:
    budget = CostBudget(DOLLAR_PER_TOKEN, 10)
    assert budget.allows(4, 6)
    assert budget.add(4, 1) == 5
    assert not budget.allows(1, 5)
    assert budget.exceeded
    assert not budget.allows(0, 0)


# --------------------------------------------------------------------------- metering


async def test_the_cap_counts_earlier_output_that_goes_back_as_thinking() -> None:
    first, base = answer(Usage(100, 4000)), estimate_tokens(REQUEST)
    cap = 4100 + base + 4000 + 10
    exact, _ = metered(CostBudget(DOLLAR_PER_TOKEN, cap), first, answer(None))
    short, inner = metered(CostBudget(DOLLAR_PER_TOKEN, cap - 1), first, answer(None))
    for provider in (exact, short):
        await collect(provider, REQUEST)
        await collect(provider, REQUEST)
    assert len(exact.requests) == 2
    assert len(inner.requests) == 1  # the second one could go over the cap


async def test_only_a_reported_global_region_avoids_the_us_price() -> None:
    price = replace(DOLLAR_PER_TOKEN, us_inference=1.1)
    base = estimate_tokens(REQUEST)
    assert not CostBudget(price, base + 10).allows(base, 10)

    def used(geo: str | None) -> Script:
        return answer(Usage(100, 0, inference_geo=geo))

    budget = CostBudget(price, math.inf)
    provider, _ = metered(budget, used(None), used("global"), used(None), used("us"), used("global"))
    for _ in range(5):
        await collect(provider, REQUEST)
    assert [r.cost_usd for r in provider.requests] == pytest.approx([110, 100, 110, 110, 110])

    # After "global", the next request is still checked, and a lost one charged, at the US price.
    both = 100 + 1.1 * (base + 10)
    for cap, sent, spent in ((both + 0.01, 2, both), (both - 0.01, 1, 100)):
        budget = CostBudget(price, cap)
        provider, inner = metered(budget, used("global"), error_round())
        await collect(provider, REQUEST)
        await collect(provider, REQUEST)
        assert len(inner.requests) == sent
        assert budget.spent == pytest.approx(spent)
    for model in ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"):
        assert find_price("anthropic", model, date(2026, 12, 21)).us_inference == 1.1
    assert find_price("openai", "gpt-6-luna", date(2026, 12, 21)).us_inference == 1


async def test_metering_records_latency_tokens_and_cost() -> None:
    inner = FakeProvider(answer(Usage(100, 7)))
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    provider = MeteredProvider(inner, budget, max_output_tokens=64, scrub=str, clock=clock(10.0, 10.25, 11.0))
    await collect(provider, REQUEST)
    (request,) = provider.requests
    assert (request.ttft_ms, request.total_ms) == (250, 1000)
    assert (request.input_tokens, request.output_tokens, request.cost_usd) == (100, 7, 107)
    assert budget.spent == 107
    assert inner.requests[0].max_output_tokens == 64


async def test_cached_tokens_are_charged_at_their_price() -> None:
    price = replace(DOLLAR_PER_TOKEN, cache_read=100_000, cache_write=2_000_000)
    budget = CostBudget(price, math.inf)
    provider, _ = metered(budget, answer(Usage(100, 7, 50, 20)), answer(Usage(100, None)))
    await collect(provider, REQUEST)
    await collect(provider, REQUEST)
    first, second = provider.requests
    assert (first.input_tokens, first.cost_usd) == (100, pytest.approx(30 + 5 + 40 + 7))
    assert second.cost_usd == pytest.approx(100 + 10)  # no output count: the cap is charged


async def test_missing_usage_is_unknown_and_charged_at_the_worst_case() -> None:
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    provider, _ = metered(budget, answer(None))
    await collect(provider, REQUEST)
    assert provider.requests[0].input_tokens is None
    assert provider.requests[0].output_tokens is None
    assert budget.spent == estimate_tokens(REQUEST) + 10


async def test_the_worst_case_writes_the_whole_prompt_to_the_cache() -> None:
    price = replace(DOLLAR_PER_TOKEN, cache_read=100_000, cache_write=1_250_000)
    worst = estimate_tokens(REQUEST) * 1.25 + 10
    assert not CostBudget(price, worst - 1).allows(estimate_tokens(REQUEST), 10)
    failed = [failure(ProviderErrorKind.SERVER, 529)]
    for script in (answer(None), failed):
        budget = CostBudget(price, worst)
        provider, inner = metered(budget, script)
        await collect(provider, REQUEST)
        assert len(inner.requests) == 1
        assert budget.spent == pytest.approx(worst)
    haiku = find_price("anthropic", "claude-haiku-5-5", date(2026, 12, 21))
    assert haiku.worst_cost(1_000_000, 0) == pytest.approx(0.625)
    assert Price(1, 1).worst_cost(1_000_000, 0) == 1


async def test_a_refusal_is_charged_what_it_reported() -> None:
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    refusal = StreamError(ProviderErrorKind.REFUSAL, "no", usage=Usage(100, 3))
    provider, _ = metered(budget, [refusal])
    await collect(provider, REQUEST)
    assert [(r.input_tokens, r.output_tokens) for r in provider.requests] == [(100, 3)]
    assert budget.spent == 103


async def test_a_request_over_the_cap_is_never_sent() -> None:
    provider, inner = metered(CostBudget(DOLLAR_PER_TOKEN, 5), answer(None))
    assert await collect(provider, REQUEST) == [StreamError(ProviderErrorKind.BAD_REQUEST, COST_CAP_MESSAGE)]
    assert inner.requests == []


def failure(kind: ProviderErrorKind, status: int | None = None, message: str = "x") -> StreamError:
    return StreamError(kind, message, status=status)


@pytest.mark.parametrize(
    ("script", "output"),
    [
        (error_round(), 10),
        ([failure(ProviderErrorKind.TIMEOUT)], 10),  # before any event: it may have been generating
        ([failure(ProviderErrorKind.NETWORK)], 10),
        ([failure(ProviderErrorKind.SERVER, 500)], 10),
        ([failure(ProviderErrorKind.SERVER, 502)], 10),
        ([failure(ProviderErrorKind.TIMEOUT, 408)], 10),
        ([failure(ProviderErrorKind.BAD_REQUEST)], 10),  # an error inside a 200 stream
        ([TextDelta("hi"), failure(ProviderErrorKind.RATE_LIMIT, 429)], 10),
        ([failure(ProviderErrorKind.RATE_LIMIT, 429)], 0),
        ([failure(ProviderErrorKind.AUTH, 401)], 0),
        ([failure(ProviderErrorKind.SERVER, 502, f"HTTP 502: {NOT_CONNECTED}")], 0),
    ],
)
async def test_failed_requests_are_charged_the_worst_case_unless_nothing_was_generated(
    script: Script, output: int
) -> None:
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    provider, _ = metered(budget, script)
    await collect(provider, REQUEST)
    assert provider.requests == []
    assert budget.spent == estimate_tokens(REQUEST) + output


async def test_a_refused_connection_costs_no_output() -> None:
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    proxy = RecordingProxy("http://127.0.0.1:9/v1")
    async with proxy:
        inner = local_adapter("http://x/v1")(ProviderConfig(ProviderKind.OPENAI_COMPAT, proxy.base_url))
        provider = MeteredProvider(inner, budget, max_output_tokens=10, scrub=str)
        await collect(provider, REQUEST)
        await provider.aclose()
    assert budget.spent == estimate_tokens(REQUEST)


async def test_an_empty_stream_is_a_provider_error() -> None:
    nothing = Done(Message.assistant(""), FinishReason.STOP, None)
    budget = CostBudget(DOLLAR_PER_TOKEN, math.inf)
    provider, _ = metered(budget, [nothing], [replace(nothing, usage=Usage(5, 0))])
    assert await collect(provider, REQUEST) == [StreamError(ProviderErrorKind.PROTOCOL, EMPTY_ANSWER_MESSAGE)]
    assert budget.spent == estimate_tokens(REQUEST) + 10
    assert len(await collect(provider, REQUEST)) == len(provider.requests) == 1  # said nothing, but answered


async def test_closing_early_closes_the_real_stream() -> None:
    provider, inner = metered(CostBudget(FREE, 1), text_round("hello"))
    stream = provider.stream(REQUEST)
    await anext(stream)
    assert isinstance(stream, AsyncGenerator)
    await stream.aclose()
    assert inner.closed_streams == 1


async def test_only_the_harness_paths_are_removed_from_requests(tmp_path: Path) -> None:
    stage = tmp_path / "cell.usda"
    layer = f"{stage.as_posix()}:SDF_FORMAT_ARGS:lmchat_session=0123abcd"
    inner = FakeProvider(answer(None))
    provider = MeteredProvider(inner, CostBudget(FREE, 1), max_output_tokens=9, scrub=path_scrubber(stage))
    said = Message.user(f"about {stage}")
    result = Message.tool(ToolResult("c", "scene_snapshot", f"root_layer: {stage}"))
    await collect(provider, ChatRequest("m", (Message.system(f"root_layer: {layer}"), said, result)))
    system, user, tool = inner.requests[0].messages
    assert system.content == "root_layer: cell.usda"
    assert user == said
    assert tool.tool_result is not None
    assert tool.tool_result.content == "root_layer: cell.usda"
    assert path_scrubber(stage)(json.dumps(str(stage))) == '"cell.usda"'
    await provider.aclose()
    assert [m.id for m in await provider.list_models()] == ["fake"]
