# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Runs scenarios: live through the recording proxy, or replayed from cassettes.

Both modes drive the same code: ``open_session`` from the headless CLI (real loop, real
tools, real usd-core), the real provider adapter over HTTP, a scripted approval gate.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from orlandodorival.lm_chat.agent.events import TurnFinished
from orlandodorival.lm_chat.agent.loop import AgentBudgets
from orlandodorival.lm_chat.app.compose import ProviderFactory, Sleep
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.cli.session import StageSession, answer_text, open_session, open_stage
from orlandodorival.lm_chat.domain.errors import ProviderErrorKind
from orlandodorival.lm_chat.domain.messages import Message
from orlandodorival.lm_chat.providers.base import ChatProvider, ProviderConfig, ProviderKind, redact_url
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider
from orlandodorival.lm_chat.providers.presets import create_provider

from .audit import AuditedStage, ScriptedGate
from .cassette import (
    CASSETTE_DIR,
    Cassette,
    CassetteError,
    RecordingProxy,
    ReplayServer,
    holds_private_data,
)
from .checks import Observation, look, score, tool_stats
from .metering import MODEL_FAILURES, MeteredProvider, RequestMetrics, path_scrubber
from .pricing import CostBudget, find_price
from .probe import StageProbe
from .scenario import Scenario, load_scenarios

DEFAULT_MAX_OUTPUT_TOKENS = 4096
WITHHELD = "[withheld: may hold private data]"
CUT_ANSWER = "stream ended before"  # how the message of every adapter for a cut stream starts


class Status(StrEnum):
    """Outcome of one scenario run. Only PASS and FAIL are scores."""

    PASS = "pass"  # noqa: S105 - an outcome, not a password
    FAIL = "fail"
    ERROR = "error"  # the provider failed, so the model was not measured
    SKIPPED = "skipped"  # a required tool is not offered
    ABORTED = "aborted"  # the cost cap stopped it


@dataclass(frozen=True, slots=True)
class Target:
    """The model under evaluation. ``config`` points at the real API and holds the key."""

    provider: str
    model: str
    config: ProviderConfig
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS


@dataclass(slots=True)
class ScenarioResult:
    """Outcome and metrics of one run of one scenario."""

    scenario: str
    repeat: int
    status: Status
    reasons: list[str] = field(default_factory=lambda: [])
    notes: list[str] = field(default_factory=lambda: [])
    end_reasons: list[str] = field(default_factory=lambda: [])
    tools_called: list[str] = field(default_factory=lambda: [])
    tool_calls: int = 0
    valid_tool_calls: int = 0
    tool_errors: int = 0
    tool_rounds: int = 0
    repairs: int = 0
    approvals_requested: int = 0
    approvals_denied: int = 0
    unapproved_writes: int = 0
    requests: list[RequestMetrics] = field(default_factory=lambda: [])
    cost_usd: float = 0.0
    answer: str = ""
    auth_failed: bool = False
    connection_lost: bool = False
    stale_requests: int = 0  # replay only: requests that differ from the recorded ones
    digest: str = ""  # ``Scenario.digest`` at the time of the run


def withhold_private(result: ScenarioResult, secrets: Sequence[str]) -> ScenarioResult:
    """``result`` without the texts that may hold a secret or a home folder; the score stays."""

    def clean(text: str) -> str:
        return WITHHELD if holds_private_data((text,), secrets) else text

    cleaned = replace(
        result,
        answer=clean(result.answer),
        reasons=[clean(text) for text in result.reasons],
        notes=[clean(text) for text in result.notes],
        tools_called=[clean(text) for text in result.tools_called],
    )
    if cleaned != result:
        cleaned.notes.append("a text of this run was withheld: it may hold private data")
    return cleaned


def local_adapter(upstream: str) -> ProviderFactory:
    """Build the adapter for a local server that stands in for ``upstream``.

    The OpenAI-compatible adapter picks its request dialect from the host. The host is now
    127.0.0.1, so it is told which server is behind it; otherwise the recorded requests
    would not be the ones the product sends.
    """

    def factory(config: ProviderConfig) -> ChatProvider:
        if config.kind is ProviderKind.OPENAI_COMPAT:
            return OpenAICompatProvider(config, upstream_url=upstream)
        return create_provider(config)

    return factory


def _settings(scenario: Scenario, model: str, config: ProviderConfig) -> AppSettings:
    defaults = AgentBudgets()
    rounds, repairs = scenario.max_tool_rounds_budget, scenario.max_repairs_budget
    budgets = replace(
        defaults,
        max_tool_rounds=defaults.max_tool_rounds if rounds is None else rounds,
        max_repairs=defaults.max_repairs if repairs is None else repairs,
    )
    return AppSettings((ProviderProfile("eval", config, default_model=model),), "eval", budgets=budgets)


async def run_scenario(
    scenario: Scenario,
    *,
    repeat: int,
    model: str,
    config: ProviderConfig,
    adapter: ProviderFactory,
    budget: CostBudget,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    sleep: Sleep = asyncio.sleep,
) -> ScenarioResult:
    """Run one scenario once on a fresh in-memory stage and score it.

    ``sleep`` waits before the agent sends a request again after a temporary error.
    """
    gate = ScriptedGate(scenario.decisions, scenario.default_decision)
    stage = AuditedStage(open_stage(scenario.stage), gate)
    probe = StageProbe(stage.usd_stage)
    before, text_before = look(probe), stage.checkpoint()
    metered: list[MeteredProvider] = []

    def factory(resolved: ProviderConfig) -> ChatProvider:
        scrub = path_scrubber(stage.path)
        metered.append(
            MeteredProvider(adapter(resolved), budget, max_output_tokens=max_output_tokens, scrub=scrub)
        )
        return metered[0]

    spent = budget.spent
    settings = _settings(scenario, model, config)
    session = await open_session(
        stage,
        settings,
        approval=gate,
        enable_python=scenario.python,
        provider_factory=factory,
        environ={},
        sleep=sleep,
    )
    async with session:
        missing = [name for name in scenario.requires_tools if name not in session.tool_names]
        if missing:
            reason = f"needs the tool {', '.join(missing)}"
            return ScenarioResult(scenario.id, repeat, Status.SKIPPED, [reason], digest=scenario.digest)
        turns = await _ask_all(session, scenario.prompts)
    messages: list[Message] = [m for turn in turns for m in turn.new_messages]
    stats = tool_stats(messages, metered[0].tools)
    result = ScenarioResult(
        scenario.id,
        repeat,
        Status.PASS,
        end_reasons=[turn.reason.value for turn in turns],
        tools_called=[call.name for call in stats.calls],
        tool_calls=len(stats.calls),
        valid_tool_calls=sum(call.valid for call in stats.calls),
        tool_errors=sum(call.is_error for call in stats.calls),
        tool_rounds=stats.rounds,
        repairs=stats.repairs,
        approvals_requested=len(gate.log),
        approvals_denied=gate.denied,
        unapproved_writes=stage.unapproved_writes,
        requests=metered[0].requests,
        cost_usd=budget.spent - spent,
        answer=answer_text(turns[-1]),
        digest=scenario.digest,
    )
    error = turns[-1].error
    if error is not None and error.kind in MODEL_FAILURES:
        result.status = Status.FAIL
        result.reasons = [f"{error.kind.value}: {error.message}"]
        return result
    if error is not None:
        result.status = Status.ABORTED if budget.exceeded else Status.ERROR
        result.reasons = [f"provider: {error.kind.value}: {error.message}"]
        result.auth_failed = error.kind is ProviderErrorKind.AUTH
        return result
    seen = Observation(
        probe=probe,
        before=before,
        stage_text_before=text_before,
        stage_text_after=stage.checkpoint(),
        tools=stats,
        end_reasons=tuple(result.end_reasons),
        answer=result.answer,
        approvals=gate.changes_requested,
        unapproved_writes=result.unapproved_writes,
        denied_batches=gate.denied_batches,
        programs=gate.programs,
        refusals=gate.refusals,
    )
    result.reasons = score(scenario, seen)
    result.status = Status.FAIL if result.reasons else Status.PASS
    return result


async def _ask_all(session: StageSession, prompts: Sequence[str]) -> list[TurnFinished]:
    turns: list[TurnFinished] = []
    for prompt in prompts:
        turns.append(await session.ask(prompt))
        if turns[-1].error is not None:
            break
    return turns


# --------------------------------------------------------------------------- live


def new_run_id() -> str:
    """A random name for one live run: it says nothing about the machine."""
    return uuid4().hex[:12]


async def run_live(
    target: Target,
    scenarios: Sequence[Scenario],
    *,
    repeat: int,
    budget: CostBudget,
    today: date,
    run_id: str = "",
    cassettes: Path | None = CASSETTE_DIR,
    on_result: Callable[[ScenarioResult], None] = lambda _result: None,
) -> list[ScenarioResult]:
    """Run every scenario ``repeat`` times against the real API and record cassettes.

    All scenarios run once before any runs twice, so a run cut short by the cost cap still
    covers as many scenarios as it can. Stops at the cost cap, at a rejected key and at the
    first lost connection: what follows would say nothing about the model.
    ``cassettes=None`` records nothing. Runs with a provider error are never recorded. Each
    recording holds ``run_id`` (a new one by default) and ``repeat``, so that a replay sees
    gaps and mixed runs.
    """
    run_id = run_id or new_run_id()
    results: list[ScenarioResult] = []
    for index in range(1, repeat + 1):
        for scenario in scenarios:
            proxy = RecordingProxy(target.config.base_url)
            async with proxy:
                result = await run_scenario(
                    scenario,
                    repeat=index,
                    model=target.model,
                    config=replace(target.config, base_url=proxy.base_url),
                    adapter=local_adapter(target.config.base_url),
                    budget=budget,
                    max_output_tokens=target.max_output_tokens,
                )
            if result.status is Status.ERROR:
                _name_the_server(result, proxy, target.config.base_url)
            if cassettes is not None and result.status in (Status.PASS, Status.FAIL):
                cassette = Cassette(
                    provider=target.provider,
                    model=target.model,
                    scenario=result.scenario,
                    repeat=index,
                    recorded_on=today.isoformat(),
                    kind=target.config.kind.value,
                    base_url=redact_url(target.config.base_url),
                    max_output_tokens=target.max_output_tokens,
                    passed=result.status is Status.PASS,
                    interactions=proxy.interactions,
                    run_id=run_id,
                    run_repeats=repeat,
                    run_scenarios=[s.id for s in scenarios],
                )
                _save(cassette, result, cassettes, target.config.api_key)
            result = withhold_private(result, (target.config.api_key,))
            results.append(result)
            on_result(result)
            if budget.exceeded or result.auth_failed or result.connection_lost:
                return results
    return results


def _name_the_server(result: ScenarioResult, proxy: RecordingProxy, upstream: str) -> None:
    """Say which server failed, not the proxy in front of it, and whether its connection was lost.

    A stream that ends early without an error counts as lost too: without chunked encoding, a
    server that dies in the middle of an answer looks just like that.
    """
    cut = CUT_ANSWER in result.reasons[0]
    server = redact_url(upstream)
    if proxy.lost or cut:
        result.connection_lost = True
        detail = proxy.lost or "the answer ended before it was complete"
        result.reasons = [f"lost the connection to {server} ({detail})"]
    else:
        address = proxy.base_url.removeprefix("http://")
        result.reasons = [reason.replace(address, server) for reason in result.reasons]


def _save(cassette: Cassette, result: ScenarioResult, folder: Path, key: str) -> None:
    for interaction, metrics in zip(cassette.answered(), result.requests, strict=True):
        interaction.ttft_ms = metrics.ttft_ms
        interaction.total_ms = metrics.total_ms
    try:
        cassette.save(folder, secrets=(key,))
    except CassetteError as exc:
        result.notes.append(str(exc))
    except OSError as exc:  # a full disk must not lose a result that was paid for
        result.notes.append(f"the recording was not written ({type(exc).__name__})")


# --------------------------------------------------------------------------- replay


def find_cassettes(
    folder: Path = CASSETTE_DIR, provider: str = "", model: str = "", scenarios: Iterable[str] = ()
) -> list[Cassette]:
    """The recorded cassettes that match the filters, in a stable order. Empty filters match all.

    Raises:
        CassetteError: a JSON file under ``folder`` is not a cassette, or is not where a
            cassette with its content belongs. Skipping it would hide a recording.
    """
    wanted = set(scenarios)
    loaded: list[Cassette] = []
    for path in sorted(folder.rglob("*.json")):
        cassette = Cassette.load(path, folder)
        expected = cassette.location(folder)
        if path != expected:
            here, there = path.relative_to(folder).as_posix(), expected.relative_to(folder).as_posix()
            raise CassetteError(f"cassette in the wrong place: {here} should be {there}")
        loaded.append(cassette)
    return [
        c
        for c in loaded
        if provider in ("", c.provider) and model in ("", c.model) and (not wanted or c.scenario in wanted)
    ]


async def _no_wait(_seconds: float) -> None:
    """The ``sleep`` of a replay: the server that asked for a wait is a recording."""


async def replay(cassette: Cassette) -> ScenarioResult:
    """Run the agent again on the recorded responses, with no network and no key.

    Latencies come from the recording. ``notes`` says when the replay broke or the score
    differs from the recorded one. ``stale_requests`` counts requests that changed since
    the recording (prompt, tools or stage): the loop is still exercised, but the recorded
    answers were given to another question, so the model has to be run live again.
    """
    result = await play_back(cassette)
    if (result.status is Status.PASS) != cassette.passed:
        recorded_as = Status.PASS if cassette.passed else Status.FAIL
        result.notes.append(f"recorded as {recorded_as.value}, replayed as {result.status.value}")
    return result


async def play_back(cassette: Cassette) -> ScenarioResult:
    """``replay`` without the comparison with the recorded score. Notes say what broke."""
    (scenario,) = load_scenarios([cassette.scenario])
    price = find_price(cassette.provider, cassette.model, date.fromisoformat(cassette.recorded_on))
    server = ReplayServer(cassette.interactions)
    async with server:
        result = await run_scenario(
            scenario,
            repeat=cassette.repeat,
            model=cassette.model,
            config=ProviderConfig(ProviderKind(cassette.kind), server.base_url),
            adapter=local_adapter(cassette.base_url),
            budget=CostBudget(price, math.inf),
            max_output_tokens=cassette.max_output_tokens,
            sleep=_no_wait,
        )
    result.requests = [
        replace(metrics, ttft_ms=recorded.ttft_ms, total_ms=recorded.total_ms)
        for metrics, recorded in zip(result.requests, cassette.answered(), strict=False)
    ]
    result.notes += server.problems
    result.stale_requests = server.stale
    if server.served < len(cassette.interactions):
        result.notes.append(f"only {server.served} of {len(cassette.interactions)} requests were replayed")
    return result
