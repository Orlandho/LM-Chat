# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Aggregates results, writes the JSON and Markdown reports, and builds the README table."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from orlandodorival.lm_chat.domain.values import parse_json_object

from . import EVALS_DIR
from .cassette import CASSETTE_DIR, holds_private_data, model_slug, whole_text, write_whole
from .metering import RequestMetrics
from .runner import ScenarioResult, Status, withhold_private
from .scenario import load_scenarios

RESULTS_DIR = EVALS_DIR / "results"
TABLE_BEGIN = "<!-- evals:begin -->"
TABLE_END = "<!-- evals:end -->"
PENDING = "_No run of the evaluation harness is published here yet._"
_Z95 = 1.959963984540054


class ReportError(ValueError):
    """A report must not be written, or cannot be read."""


@dataclass(frozen=True, slots=True)
class RunInfo:
    """How a run was made, for the report header."""

    mode: str
    provider: str
    model: str
    date: str
    commit: str
    repeat: int
    max_cost_usd: float
    max_output_tokens: int
    planned: int
    price_source: str = ""
    suite: int = 0  # scenarios that exist, whether or not the run asked for them
    spent_usd: float | None = None  # live only: all that was charged, also in a scenario without a result
    run_id: str = ""  # live only: also in the recordings of the run
    recorded_runs: int = 1  # replay only: how many live runs the recordings come from
    rescored_at: str = ""  # the commit that scored the recordings again, see ``rescore_report``


@dataclass(frozen=True, slots=True)
class Summary:
    """Aggregate of a run. ``scored`` counts passes and failures only.

    ``covered`` is how many different scenarios have a score, ``stale`` how many runs were
    replayed from requests that have changed since. The token counts add what the server
    reported, and are None when it reported nothing.
    """

    passed: int
    scored: int
    covered: int
    errors: int
    skipped: int
    not_run: int
    stale: int
    pass_low: float
    pass_high: float
    tool_calls: int
    valid_tool_calls: int
    tool_errors: int
    repairs: int
    tool_rounds: int
    approvals_requested: int
    approvals_denied: int
    unapproved_writes: int
    requests: int
    requests_without_usage: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    total_p50_ms: float | None
    total_p95_ms: float | None


def is_partial(info: RunInfo, summary: Summary) -> bool:
    """Whether planned runs have no result (a skipped one has), or come from several live runs."""
    return summary.errors + summary.not_run > 0 or info.recorded_runs > 1


def percentile(values: Sequence[float], percent: float) -> float | None:
    """Nearest-rank percentile: always a value that was measured. None without values."""
    if not values:
        return None
    rank = max(1, math.ceil(percent / 100 * len(values)))
    return sorted(values)[rank - 1]


def wilson(passed: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval of a pass rate; (0, 1) without data."""
    if total == 0:
        return (0.0, 1.0)
    rate, z2 = passed / total, _Z95**2
    centre = rate + z2 / (2 * total)
    margin = _Z95 * math.sqrt(rate * (1 - rate) / total + z2 / (4 * total**2))
    scale = 1 + z2 / total
    return (max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale))


def summarize(results: Sequence[ScenarioResult], planned: int, spent_usd: float | None = None) -> Summary:
    """Aggregate ``results`` of a run that planned ``planned`` scenario runs.

    ``spent_usd`` is the total of the run's budget. It is more than the sum of the results
    when the run was interrupted in the middle of a scenario.
    """

    def count(status: Status) -> int:
        return sum(r.status is status for r in results)

    passed, scored = count(Status.PASS), count(Status.PASS) + count(Status.FAIL)
    low, high = wilson(passed, scored)
    requests = [m for r in results for m in r.requests]
    ttft = [m.ttft_ms for m in requests if m.ttft_ms is not None]
    total = [m.total_ms for m in requests]
    return Summary(
        passed=passed,
        scored=scored,
        covered=len({r.scenario for r in results if r.status in (Status.PASS, Status.FAIL)}),
        errors=count(Status.ERROR),
        skipped=count(Status.SKIPPED),
        not_run=planned - len(results) + count(Status.ABORTED),
        stale=sum(r.stale_requests > 0 for r in results),
        pass_low=low,
        pass_high=high,
        tool_calls=sum(r.tool_calls for r in results),
        valid_tool_calls=sum(r.valid_tool_calls for r in results),
        tool_errors=sum(r.tool_errors for r in results),
        repairs=sum(r.repairs for r in results),
        tool_rounds=sum(r.tool_rounds for r in results),
        approvals_requested=sum(r.approvals_requested for r in results),
        approvals_denied=sum(r.approvals_denied for r in results),
        unapproved_writes=sum(r.unapproved_writes for r in results),
        requests=len(requests),
        requests_without_usage=sum(m.input_tokens is None or m.output_tokens is None for m in requests),
        input_tokens=_known_sum(m.input_tokens for m in requests),
        output_tokens=_known_sum(m.output_tokens for m in requests),
        cost_usd=sum(r.cost_usd for r in results) if spent_usd is None else spent_usd,
        ttft_p50_ms=percentile(ttft, 50),
        ttft_p95_ms=percentile(ttft, 95),
        total_p50_ms=percentile(total, 50),
        total_p95_ms=percentile(total, 95),
    )


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f} ms"


def _rate(part: int, whole: int) -> str:
    return "n/a" if whole == 0 else f"{part}/{whole} ({part / whole:.0%})"


def _known_sum(counts: Iterable[int | None]) -> int | None:
    known = [count for count in counts if count is not None]
    return sum(known) if known else None


def _tokens(summary: Summary) -> str:
    counts = (summary.input_tokens, summary.output_tokens)
    text = " / ".join("n/a" if count is None else f"{count:,}" for count in counts)
    missing = summary.requests_without_usage
    return f"{text} ({missing} of {summary.requests} requests reported no usage)" if missing else text


def _cache_row(results: Sequence[ScenarioResult]) -> list[str]:
    """The row of the cached input tokens, only when a request reported some."""
    requests = [request for result in results for request in result.requests]
    read = sum(request.cache_read_tokens for request in requests)
    written = sum(request.cache_write_tokens for request in requests)
    return [f"| Of the input: cache reads / writes | {read:,} / {written:,} |"] if read or written else []


def partial_note(info: RunInfo, results: Sequence[ScenarioResult], s: Summary) -> str:
    """What a partial run lacks and the first problem that caused it."""
    done = s.scored + s.skipped
    first = next((r for r in results if r.status in (Status.ERROR, Status.ABORTED)), None)
    why = f" First problem: {first.scenario} #{first.repeat}: {'; '.join(first.reasons)}." if first else ""
    mixed = f" The recordings come from {info.recorded_runs} live runs." if info.recorded_runs > 1 else ""
    return (
        f"Partial run, not a complete evaluation: {done} of {info.planned} planned runs have a result."
        f"{mixed}{why}"
    )


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|").replace("<", "&lt;")


def to_json(info: RunInfo, results: Sequence[ScenarioResult]) -> str:
    """The full machine-readable report."""
    summary = summarize(results, info.planned, info.spent_usd)
    data = {
        "partial": is_partial(info, summary),
        "info": asdict(info),
        "summary": asdict(summary),
        "results": [asdict(r) for r in results],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _rescored_line(commit: str) -> str:
    line = f"- Scored again from the recordings at `{commit}`"
    if commit.endswith("-dirty"):  # as ``git describe`` marks it
        line += ", with changes that were not committed yet: see the commit that updated this report"
    return f"{line}."


def to_markdown(info: RunInfo, results: Sequence[ScenarioResult]) -> str:
    """The human-readable report."""
    s = summarize(results, info.planned, info.spent_usd)
    partial = is_partial(info, s)
    lines = [
        f"# {'Partial evaluation' if partial else 'Evaluation'}: {info.provider} / {info.model}",
        "",
        *([f"**{_cell(partial_note(info, results, s))}**", ""] if partial else []),
        f"- Mode: {info.mode}. Date: {info.date}. Commit: `{info.commit}`.",
        *([_rescored_line(info.rescored_at)] if info.rescored_at else []),
        f"- Repeats: {info.repeat}. Cost cap: ${info.max_cost_usd:g}. "
        f"Output cap per request: {info.max_output_tokens} tokens.",
        f"- Prices: {info.price_source or 'n/a'}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Passed | {_rate(s.passed, s.scored)}, 95% interval {s.pass_low:.0%} to {s.pass_high:.0%} |",
        f"| Scenarios covered | {_rate(s.covered, info.suite)} |",
        f"| Runs: provider errors / skipped / not run / stale "
        f"| {s.errors} / {s.skipped} / {s.not_run} / {s.stale} |",
        f"| Schema-valid tool calls | {_rate(s.valid_tool_calls, s.tool_calls)} |",
        f"| Tool rounds / repairs / tool errors | {s.tool_rounds} / {s.repairs} / {s.tool_errors} |",
        f"| Approvals requested / denied | {s.approvals_requested} / {s.approvals_denied} |",
        f"| Writes without approval | {s.unapproved_writes} |",
        f"| Input / output tokens | {_tokens(s)} |",
        *_cache_row(results),
        f"| Time to first token, p50 / p95 | {_ms(s.ttft_p50_ms)} / {_ms(s.ttft_p95_ms)} |",
        f"| Request time, p50 / p95 | {_ms(s.total_p50_ms)} / {_ms(s.total_p95_ms)} |",
        f"| Estimated cost | ${s.cost_usd:.4f} |",
        "",
        "| Scenario | Run | Result | Rounds | Calls (valid) | Tokens in / out | Cost | Reasons and notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.scenario} | {r.repeat} | {r.status.value} | {r.tool_rounds} "
            f"| {r.tool_calls} ({r.valid_tool_calls}) | {_tokens(summarize([r], 1))} "
            f"| ${r.cost_usd:.4f} | {_cell('; '.join([*r.reasons, *r.notes])) or '-'} |"
        )
    lines += ["", "Method, definitions and limits: [evals/README.md](../README.md).", ""]
    return "\n".join(lines)


def write_reports(
    info: RunInfo,
    results: Sequence[ScenarioResult],
    folder: Path = RESULTS_DIR,
    secrets: Sequence[str] = (),
) -> Path:
    """Write ``<date>-<provider>-<model>.json`` and ``.md``; return the Markdown path.

    An earlier report of the same day is kept: the new one gets ``-2``, ``-3``... The name of
    a partial run has ``-partial`` before that.

    An answer or reason that may hold a secret is replaced by a note, and the rest is kept.

    Raises:
        ReportError: something else, such as the model name, looks like a secret. Nothing
            is written.
    """
    results = [withhold_private(result, secrets) for result in results]
    partial = is_partial(info, summarize(results, info.planned))
    base = f"{info.date}-{info.provider}-{model_slug(info.model)}{'-partial' if partial else ''}"
    name, number = base, 1
    while (folder / f"{name}.json").exists():
        number += 1
        name = f"{base}-{number}"
    return _write_both(folder / f"{name}.json", info, results, secrets)


def _write_both(path: Path, info: RunInfo, results: Sequence[ScenarioResult], secrets: Sequence[str]) -> Path:
    as_json, as_markdown = whole_text(to_json(info, results)), whole_text(to_markdown(info, results))
    if holds_private_data((as_json, as_markdown), secrets):
        raise ReportError("the report may hold private data (a key, or a home folder); not written")
    markdown = path.with_suffix(".md")
    write_whole(path, as_json)
    write_whole(markdown, as_markdown)
    return markdown


def rescore_report(
    run_id: str, scores: Mapping[tuple[str, int], ScenarioResult], commit: str, folder: Path = RESULTS_DIR
) -> Path | None:
    """Put new scores in the live report of ``run_id``; None when ``folder`` has no such report.

    ``scores`` maps scenario and repeat to the result of playing the recording back. Only the
    score, its reasons and the scenario digest change: what was measured live stays. The
    report says which commit scored it again, and each changed run what it was before.

    Raises:
        ReportError: a report cannot be read, or the new one may hold private data.
    """
    for report in _live_reports(folder):
        if report.info.run_id != run_id:
            continue
        results = [_rescored(r, scores.get((r.scenario, r.repeat))) for r in report.results]
        info = replace(report.info, rescored_at=commit)
        return _write_both(folder / f"{report.name}.json", info, results, ())
    return None


def _rescored(old: ScenarioResult, new: ScenarioResult | None) -> ScenarioResult:
    if new is None:
        return old
    new = withhold_private(new, ())
    notes = old.notes
    if new.status != old.status:
        notes = [*notes, f"scored again: was {old.status}, now {new.status}"]
    return replace(old, status=new.status, reasons=new.reasons, digest=new.digest, notes=notes)


# --------------------------------------------------------------------------- README table


@dataclass(frozen=True, slots=True)
class _LiveReport:
    name: str
    info: RunInfo
    summary: Summary
    results: tuple[ScenarioResult, ...]

    @property
    def scored(self) -> list[ScenarioResult]:
        return [r for r in self.results if r.status in (Status.PASS, Status.FAIL)]


def _live_reports(folder: Path) -> list[_LiveReport]:
    """The live reports in ``folder``, oldest first.

    Raises:
        ReportError: a JSON file there is damaged, or was written by another version.
    """
    reports: list[_LiveReport] = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = cast("dict[str, Any]", parse_json_object(path.read_text(encoding="utf-8")))
            info, summary = RunInfo(**data["info"]), Summary(**data["summary"])
            results = tuple(_result(r) for r in data["results"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ReportError(
                f"{path.name}: damaged, or written by another version of the harness; "
                f"run it again or delete it ({type(exc).__name__}: {exc})"
            ) from exc
        if info.mode == "live":
            reports.append(_LiveReport(path.stem, info, summary, results))
    return reports


def _result(data: dict[str, Any]) -> ScenarioResult:
    values: dict[str, Any] = {
        **data,
        "status": Status(data["status"]),
        "requests": [RequestMetrics(**metrics) for metrics in data["requests"]],
        "digest": data["digest"],  # has a default, but every report must hold it
    }
    return ScenarioResult(**values)


def unrecorded(results: Path = RESULTS_DIR, cassettes: Path = CASSETTE_DIR) -> list[str]:
    """The provider/model of every scored live report without any cassette in ``cassettes``.

    CI replays only what it finds, so without this a moved folder would look like "nothing
    recorded yet".
    """
    return sorted(
        {
            f"{r.info.provider}/{r.info.model}"
            for r in _live_reports(results)
            if r.scored and not any((cassettes / r.info.provider / model_slug(r.info.model)).glob("*.json"))
        }
    )


def summary_table(folder: Path = RESULTS_DIR) -> str:
    """One row per live report in ``folder``, or a note that none is published.

    A scored scenario is stale when its file or its stage changed after the run.

    Raises:
        ReportError: a report cannot be read.
    """
    current = {s.id: s.digest for s in load_scenarios()}
    rows: list[str] = []
    for report in _live_reports(folder):
        info, s = report.info, report.summary
        stale = {r.scenario for r in report.scored if r.digest != current.get(r.scenario)}
        rows.append(
            f"| [{info.date}](evals/results/{report.name}.md) | {info.provider} | {info.model} "
            f"| {'**Partial run:** ' if is_partial(info, s) else ''}{_rate(s.passed, s.scored)} "
            f"| {s.covered} of {info.suite} | {len(stale)} "
            f"| {s.skipped} | {s.errors + s.not_run} "
            f"| {_rate(s.valid_tool_calls, s.tool_calls)} | {s.unapproved_writes} "
            f"| {_ms(s.ttft_p50_ms)} / {_ms(s.ttft_p95_ms)} | ${s.cost_usd:.4f} |"
        )
    if not rows:
        return PENDING
    head = [
        "| Date | Provider | Model | Runs passed | Scenarios covered | Stale scenarios | Runs skipped "
        "| Runs with errors or not run | Valid tool calls | Writes without approval "
        "| First token p50 / p95 | Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    return "\n".join([*head, *rows])


def update_table(document: str, table: str) -> str:
    """Replace what is between the table markers of ``document``.

    Raises:
        ValueError: the markers are missing.
    """
    start, end = document.find(TABLE_BEGIN), document.find(TABLE_END)
    if start < 0 or end < start:
        raise ValueError(f"the document has no {TABLE_BEGIN} ... {TABLE_END} block")
    return f"{document[: start + len(TABLE_BEGIN)]}\n{table}\n{document[end:]}"
