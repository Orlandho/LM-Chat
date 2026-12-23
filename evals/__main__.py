# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``python -m evals``: ``list`` the scenarios, ``run`` them, or print the README ``table``.

Exit status: 0 the run is complete (failed scenarios are a result, not an error), 1 the
run is not complete or not trustworthy (provider errors, a lost connection, which stops
the run, the cost cap, a write without approval, nothing scored, a refused report, a
replay that breaks, scores differently or has no recording), 2 wrong usage or a provider that is not
available. Skipped scenarios and stale recordings (what is sent to the model changed since) are
reported but do not fail, except that ``run --mode replay --fail-on-stale``, which CI uses,
names the stale recordings and exits with 1.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess  # nosec
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path

from . import REPO_ROOT  # isort: skip - puts the extension on sys.path

from orlandodorival.lm_chat.app.settings import default_settings
from orlandodorival.lm_chat.domain.errors import ProviderError
from orlandodorival.lm_chat.providers.base import ProviderConfig
from orlandodorival.lm_chat.providers.presets import create_provider

from .cassette import CASSETTE_DIR, CassetteError
from .pricing import LOCAL_PROVIDERS, CostBudget, PriceError, find_price
from .report import (
    RESULTS_DIR,
    ReportError,
    RunInfo,
    is_partial,
    partial_note,
    rescore_report,
    summarize,
    summary_table,
    to_markdown,
    update_table,
    write_reports,
)
from .runner import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ScenarioResult,
    Status,
    Target,
    find_cassettes,
    new_run_id,
    play_back,
    replay,
    run_live,
)
from .scenario import ScenarioError, load_scenarios

# Preset name: profile of ``default_settings`` and the low-cost default model.
PRESETS = {
    "lm_studio": ("LM Studio", "gemma-4-12b"),
    "ollama": ("Ollama", ""),
    "openai": ("OpenAI", "gpt-5.4-mini"),
    "anthropic": ("Anthropic", "claude-haiku-5-5"),
    "gemini": ("Gemini", "gemini-3.8-flash"),
}
_PROBE_TIMEOUT_S = 2.0


class UsageError(Exception):
    """The command cannot run as asked."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals", description="Evaluate the LM-Chat agent.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the scenarios")
    table = commands.add_parser("table", help="print the results table for the README")
    table.add_argument("--write", type=Path, metavar="FILE", help="update the marked block of FILE instead")
    run = commands.add_parser("run", help="run scenarios against a model, or replay recorded runs")
    run.add_argument("--mode", choices=("live", "replay"), default="live")
    run.add_argument("--provider", choices=tuple(PRESETS), help="required in live mode; a filter in replay")
    run.add_argument("--model", default="", help="model id (default: a low-cost one)")
    run.add_argument("--scenarios", nargs="+", default=[], metavar="ID", help="default: all")
    run.add_argument("--repeat", type=int, default=1, help="runs per scenario, live only (default 1)")
    run.add_argument("--max-cost-usd", type=float, default=1.0, help="cost cap of the run (default 1)")
    run.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="per request")
    run.add_argument("--no-record", action="store_true", help="live only: do not write cassettes")
    run.add_argument(
        "--fail-on-stale",
        action="store_true",
        help="replay only: exit with 1 if a request differs from the recorded one",
    )
    rescore = commands.add_parser(
        "rescore", help="after a change to the checks: score the recordings again and update their reports"
    )
    rescore.add_argument("--provider", choices=tuple(PRESETS), help="default: all")
    rescore.add_argument("--model", default="", help="default: all")
    for command in (run, rescore):
        command.add_argument("--cassettes", type=Path, default=CASSETTE_DIR, help=argparse.SUPPRESS)
        command.add_argument("--results", type=Path, default=RESULTS_DIR, help=argparse.SUPPRESS)
    return parser


def resolve_config(provider: str, environ: Mapping[str, str]) -> ProviderConfig:
    """The endpoint of a preset, with its key from the environment. Reads no settings file.

    Raises:
        UsageError: a cloud provider has no key in the environment.
    """
    profile = default_settings().profile(PRESETS[provider][0])
    config = profile.resolved_config(environ)
    if provider not in LOCAL_PROVIDERS and not config.api_key:
        raise UsageError(f"{provider}: set {' or '.join(profile.api_key_env)} in the environment")
    return config


async def choose_model(provider: str, wanted: str, config: ProviderConfig) -> str:
    """Check that the provider answers, and settle the model id.

    A local server names its models its own way, so the default is matched as a substring
    of the ids it lists. A cloud model id is used as given.

    Raises:
        UsageError: the provider does not answer or has no matching model.
    """
    client = create_provider(replace(config, connect_timeout_s=_PROBE_TIMEOUT_S))
    try:
        listed = [m.id for m in await client.list_models()]
    except ProviderError as exc:
        raise UsageError(f"{provider} is not available: {exc}") from exc
    finally:
        await client.aclose()
    if wanted:
        return wanted
    default = PRESETS[provider][1]
    if provider not in LOCAL_PROVIDERS and default:
        return default
    match = next((name for name in listed if default and default in name.lower()), None)
    if match is None:
        raise UsageError(f"{provider}: choose a --model. Listed: {', '.join(listed[:20]) or 'none'}")
    return match


def _commit() -> str:
    command = ["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty", "--exclude=*"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip()


def _print_result(result: ScenarioResult) -> None:
    detail = "; ".join([*result.reasons, *result.notes])
    if result.stale_requests:
        detail += f" (stale: {result.stale_requests} request(s) changed since the recording)"
    print(f"{result.status.value:8} {result.scenario} #{result.repeat}" + (f"  {detail}" if detail else ""))


async def _live(args: argparse.Namespace, environ: Mapping[str, str]) -> int:
    if args.fail_on_stale:
        raise UsageError("--fail-on-stale needs --mode replay")
    if not args.provider:
        raise UsageError("live mode needs --provider")
    if args.repeat < 1 or args.max_output_tokens < 1 or not args.max_cost_usd > 0:
        raise UsageError("--repeat, --max-output-tokens and --max-cost-usd must be positive")
    scenarios = load_scenarios(args.scenarios)
    config = resolve_config(args.provider, environ)
    model = await choose_model(args.provider, args.model, config)
    today = datetime.now(UTC).date()
    price = find_price(args.provider, model, today)
    budget = CostBudget(price, args.max_cost_usd)
    info = RunInfo(
        mode="live",
        provider=args.provider,
        model=model,
        date=today.isoformat(),
        commit=_commit(),
        repeat=args.repeat,
        max_cost_usd=args.max_cost_usd,
        max_output_tokens=args.max_output_tokens,
        planned=len(scenarios) * args.repeat,
        price_source=f"{price.source} (checked {price.checked_on})" if price.checked_on else price.source,
        suite=len(load_scenarios()),
        run_id=new_run_id(),
    )
    results: list[ScenarioResult] = []

    def keep(result: ScenarioResult) -> None:
        results.append(result)
        _print_result(result)

    written = True
    try:
        await run_live(
            Target(args.provider, model, config, args.max_output_tokens),
            scenarios,
            repeat=args.repeat,
            budget=budget,
            today=today,
            run_id=info.run_id,
            cassettes=None if args.no_record else args.cassettes,
            on_result=keep,
        )
    finally:  # an interrupted run still reports the results that were paid for
        if results or budget.spent:
            written = _report(replace(info, spent_usd=budget.spent), results, args.results, config.api_key)
    s = summarize(results, info.planned)
    complete = s.scored and not (s.errors or s.not_run or s.unapproved_writes)
    return 0 if complete and written else 1


def _report(info: RunInfo, results: Sequence[ScenarioResult], folder: Path, key: str) -> bool:
    """Write the reports and print the totals. False when the reports were refused."""
    s = summarize(results, info.planned, info.spent_usd)
    path, refused = None, ""
    try:  # before any print: a console that fails must not lose a run that was paid for
        path = write_reports(info, results, folder, (key,))
    except ReportError as exc:
        refused = str(exc)
    except OSError as exc:  # such as a full disk: the totals below are then all that is left
        refused = f"the report was not written ({type(exc).__name__})"
    print(
        f"\nPassed {s.passed}/{s.scored}, covered {s.covered} of {info.suite} scenarios, "
        f"skipped {s.skipped}, errors {s.errors}, not run {s.not_run}, estimated cost ${s.cost_usd:.4f}"
    )
    if results and results[-1].connection_lost:
        print("The run stopped there: the connection to the server was lost.")
    if is_partial(info, s):
        print(partial_note(info, results, s))
    if path is None:
        print(f"error: {refused}", file=sys.stderr)
        return False
    print(f"Report: {path}")
    return True


def _gaps(asked: Sequence[str], repeats: int, recorded: set[tuple[str, int]]) -> list[str]:
    """What has no recording: a scenario by its id, or one of its repeats as ``id #2``."""
    gaps: list[str] = []
    for scenario in asked:
        missing = [n for n in range(1, repeats + 1) if (scenario, n) not in recorded]
        gaps += [scenario] if len(missing) == repeats else [f"{scenario} #{n}" for n in missing]
    return gaps


async def _replay(args: argparse.Namespace) -> int:
    asked = [s.id for s in load_scenarios(args.scenarios)]
    suite = len(load_scenarios())
    cassettes = find_cassettes(args.cassettes, args.provider or "", args.model, args.scenarios)
    if not cassettes:
        print("Nothing was replayed: no recorded run matches.", file=sys.stderr)
        return 1
    status = 0
    stale: list[str] = []
    runs: dict[tuple[str, str], list[ScenarioResult]] = {}
    for cassette in cassettes:
        result = await replay(cassette)
        _print_result(result)
        if result.stale_requests:
            stale.append(cassette.location(args.cassettes).relative_to(args.cassettes).as_posix())
        runs.setdefault((cassette.provider, cassette.model), []).append(result)
        scored = result.status in (Status.PASS, Status.FAIL)
        if result.notes or result.unapproved_writes or not scored:
            status = 1
    for (provider, model), results in runs.items():
        recorded = [c for c in cassettes if (c.provider, c.model) == (provider, model)]
        repeats = max(max(c.repeat, c.run_repeats) for c in recorded)
        missing = _gaps(asked, repeats, {(c.scenario, c.repeat) for c in recorded})
        # Unless asked by name, a run is complete with what it planned: not with scenarios added later.
        planned = {scenario for c in recorded for scenario in c.run_scenarios}
        expected = asked if args.scenarios or not planned else sorted(planned)
        if missing:
            print(f"Not recorded for {provider}/{model}: {', '.join(missing)}")
            if args.scenarios:  # asked for by name
                status = 1
        info = RunInfo(
            mode="replay (latency and tokens as recorded)",
            provider=provider,
            model=model,
            date=max(c.recorded_on for c in recorded),
            commit=_commit(),
            repeat=repeats,
            max_cost_usd=0.0,
            max_output_tokens=recorded[0].max_output_tokens,
            planned=len(expected) * repeats,
            suite=suite,
            recorded_runs=len({c.run_id for c in recorded}),
        )
        print("\n" + to_markdown(info, results))
    if args.fail_on_stale and stale:
        print(
            f"error: {len(stale)} stale recording(s): something that is sent to the model changed (the "
            "prompt, a tool or its results, a stage, the agent loop or a provider adapter), so the answers "
            "are for another request. Run these scenarios live again:",
            *stale,
            sep="\n  ",
            file=sys.stderr,
        )
        return 1
    return status


async def _rescore(args: argparse.Namespace) -> int:
    """Score the recordings with today's checks, and update them and their live reports."""
    cassettes = find_cassettes(args.cassettes, args.provider or "", args.model)
    if not cassettes:
        print("Nothing was scored again: no recorded run matches.", file=sys.stderr)
        return 1
    status, commit = 0, _commit()  # before the recordings change, which would mark it as dirty too
    scores: dict[str, dict[tuple[str, int], ScenarioResult]] = {}
    for cassette in cassettes:
        name = f"{cassette.scenario} #{cassette.repeat}"
        result = await play_back(cassette)
        scored = result.status in (Status.PASS, Status.FAIL)
        if result.notes or result.stale_requests or not scored:
            why = "; ".join(result.notes) or "its requests changed since the recording"
            print(f"kept     {name}  {why}: run it live again")
            status = 1
            continue
        scores.setdefault(cassette.run_id, {})[cassette.scenario, cassette.repeat] = result
        passed = result.status is Status.PASS
        if passed != cassette.passed:
            was = Status.PASS if cassette.passed else Status.FAIL
            print(f"changed  {name}  {was.value} -> {result.status.value}")
            replace(cassette, passed=passed).save(args.cassettes)
    for run_id, results in scores.items():
        path = rescore_report(run_id, results, commit, args.results)
        print(f"Report: {path or f'none for run {run_id}'}")
    print("Read the diff, then refresh the README with: python -m evals table --write README.md")
    return status


def _table(write: Path | None) -> int:
    table = summary_table()
    if write is None:
        print(table)
        return 0
    text = update_table(write.read_text(encoding="utf-8"), table)
    write.write_text(text, encoding="utf-8", newline="\n")
    return 0


def _list() -> int:
    for scenario in load_scenarios():
        print(f"{scenario.id:28} {scenario.title}")
    return 0


def _tolerate_any_text() -> None:
    """Escape what the console cannot show: Windows gives redirected output a narrow encoding."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Run the command line and return the exit status."""
    _tolerate_any_text()
    args = _parser().parse_args(argv)
    try:
        if args.command == "list":
            return _list()
        if args.command == "table":
            return _table(args.write)
        if args.command == "rescore":
            return asyncio.run(_rescore(args))
        if args.mode == "replay":
            return asyncio.run(_replay(args))
        return asyncio.run(_live(args, os.environ if environ is None else environ))
    except (UsageError, ScenarioError, PriceError, CassetteError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
