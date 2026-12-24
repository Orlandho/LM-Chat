# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Metric arithmetic, reports, the README table and the command line."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any

import pytest

from evals import REPO_ROOT, __main__, runner
from evals.cassette import CASSETTE_DIR
from evals.metering import RequestMetrics
from evals.pricing import Price
from evals.report import (
    PENDING,
    TABLE_BEGIN,
    TABLE_END,
    ReportError,
    RunInfo,
    percentile,
    summarize,
    summary_table,
    to_markdown,
    unrecorded,
    update_table,
    wilson,
    write_reports,
)
from evals.runner import WITHHELD, ScenarioResult, Status, find_cassettes
from evals.scenario import Scenario, load_scenarios
from orlandodorival.lm_chat.providers import ProviderConfig

from ..providers.fake_server import SENTINEL_KEY, FakeServer, Script, sse
from .helpers import written

INFO = RunInfo(
    "live", "openai", "vendor/m", "2026-12-21", "abc1234", 1, 1.0, 4096, 6, "https://x (checked)", 11
)
RESULTS = [
    ScenarioResult(
        "a",
        1,
        Status.PASS,
        tool_calls=3,
        valid_tool_calls=2,
        tool_rounds=2,
        repairs=1,
        approvals_requested=2,
        approvals_denied=1,
        requests=[RequestMetrics(100, 1000, 10, 5, 0.25), RequestMetrics(300, 3000, 20, 5, 0.25)],
        cost_usd=0.5,
    ),
    ScenarioResult(
        "b", 1, Status.FAIL, ["scene: x | y\n<z>"], requests=[RequestMetrics(None, 2000, None, None, 0)]
    ),
    ScenarioResult("c", 1, Status.SKIPPED),
    ScenarioResult("d", 1, Status.ERROR),
    ScenarioResult("e", 1, Status.ABORTED),
]


# --------------------------------------------------------------------------- arithmetic


def test_percentiles_are_measured_values() -> None:
    values = [float(v) for v in range(20, 0, -1)]
    assert (percentile(values, 50), percentile(values, 95), percentile(values, 100)) == (10, 19, 20)
    assert percentile([7.0], 95) == 7
    assert percentile([], 50) is None


def test_wilson_interval() -> None:
    assert wilson(0, 0) == (0, 1)
    assert wilson(9, 10) == pytest.approx((0.5958, 0.9821), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


def test_summary_scores_only_passes_and_failures() -> None:
    s = summarize(RESULTS, planned=6)
    assert (s.passed, s.scored, s.errors, s.skipped, s.not_run) == (1, 2, 1, 1, 2)
    assert (s.tool_calls, s.valid_tool_calls, s.repairs, s.approvals_denied) == (3, 2, 1, 1)
    assert (s.input_tokens, s.output_tokens, s.requests_without_usage) == (30, 10, 1)
    assert (s.ttft_p50_ms, s.ttft_p95_ms, s.total_p50_ms, s.total_p95_ms) == (100, 300, 2000, 3000)
    assert s.cost_usd == 0.5


# --------------------------------------------------------------------------- reports


def test_markdown_report() -> None:
    text = to_markdown(INFO, [*RESULTS, ScenarioResult("a", 2, Status.PASS, stale_requests=3)])
    assert "| Passed | 2/3 (67%), 95% interval 21% to 94% |" in text
    assert "- Repeats: 1. Cost cap: $1. Output cap per request: 4096 tokens." in text
    assert "Scored again" not in text
    assert "at `abc`.\n" in to_markdown(replace(INFO, rescored_at="abc"), RESULTS)
    assert "at `abc-dirty`, with changes that were not" in to_markdown(
        replace(INFO, rescored_at="abc-dirty"), RESULTS
    )
    assert "| Scenarios covered | 2/11 (18%) |" in text
    assert "| Runs: provider errors / skipped / not run / stale | 1 / 1 / 1 / 1 |" in text
    assert "| Schema-valid tool calls | 2/3 (67%) |" in text
    assert "30 / 10 (1 of 3 requests reported no usage)" in text
    assert "scene: x \\| y &lt;z> |" in text
    assert "| b | 1 | fail | 0 | 0 (0) | n/a / n/a (1 of 1 requests reported no usage) |" in text


def test_tokens_nobody_reported_are_unknown_and_not_zero() -> None:
    silent = [ScenarioResult("a", 1, Status.PASS, requests=[RequestMetrics(1, 2, None, None, 0)])]
    s = summarize(silent, planned=1)
    assert (s.input_tokens, s.output_tokens, s.requests_without_usage) == (None, None, 1)
    assert "| Input / output tokens | n/a / n/a (1 of 1 requests reported no usage) |" in to_markdown(
        INFO, silent
    )


def test_cached_tokens_are_shown_as_a_part_of_the_input() -> None:
    requests = [RequestMetrics(1, 2, 3000, 5, 0, 0, 2900), RequestMetrics(1, 2, 3500, 5, 0, 2900, 0)]
    text = to_markdown(INFO, [ScenarioResult("a", 1, Status.PASS, requests=requests)])
    assert (
        "| Input / output tokens | 6,500 / 10 |\n| Of the input: cache reads / writes | 2,900 / 2,900 |"
        in text
    )
    assert "cache reads" not in to_markdown(INFO, RESULTS)


def test_a_partial_live_run_says_so_everywhere(tmp_path: Path) -> None:
    lost = ScenarioResult("b", 1, Status.ERROR, ["lost the connection to http://x (E)"], connection_lost=True)
    skipped = ScenarioResult("c", 1, Status.SKIPPED)
    path = write_reports(INFO, [RESULTS[0], skipped, lost], tmp_path)
    assert path.stem == "2026-12-21-openai-vendor--m-partial"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Partial evaluation: openai / vendor/m\n")
    assert "not a complete evaluation: 2 of 6 planned runs have a result. First problem: b #1: lost" in text
    assert "| **Partial run:** 1/1 (100%) |" in summary_table(tmp_path)


@pytest.mark.parametrize("mode", ["live", "replay"])
def test_a_complete_run_is_not_called_partial(tmp_path: Path, mode: str) -> None:
    done = [RESULTS[0], RESULTS[1], RESULTS[2]]
    path = write_reports(replace(INFO, mode=mode, planned=3), done, tmp_path)
    assert "artial" not in path.name + path.read_text(encoding="utf-8") + summary_table(tmp_path)


def test_a_report_without_data_says_so() -> None:
    text = to_markdown(INFO, [])
    assert "| Passed | n/a, 95% interval 0% to 100% |" in text
    assert "| Time to first token, p50 / p95 | n/a / n/a |" in text


def test_reports_never_overwrite_each_other(tmp_path: Path) -> None:
    info = replace(INFO, planned=1)
    first, second = write_reports(info, RESULTS[:1], tmp_path), write_reports(info, RESULTS[1:2], tmp_path)
    assert (first.name, second.name) == (
        "2026-12-21-openai-vendor--m.md",
        "2026-12-21-openai-vendor--m-2.md",
    )
    data = json.loads(first.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["partial"] is False
    assert data["summary"]["passed"] == 1
    assert data["results"][0]["status"] == "pass"


def test_summary_table_lists_live_runs_only(tmp_path: Path) -> None:
    assert summary_table(tmp_path) == PENDING
    write_reports(replace(INFO, mode="replay", date="2026-12-20"), RESULTS, tmp_path)
    assert summary_table(tmp_path) == PENDING
    write_reports(INFO, RESULTS, tmp_path)
    *_, row = summary_table(tmp_path).splitlines()
    assert row.startswith(
        "| [2026-12-21](evals/results/2026-12-21-openai-vendor--m-partial.md) | openai | vendor/m "
    )
    # "a" and "b" are not scenarios of today, so both scores are stale.
    assert "| **Partial run:** 1/2 (50%) | 2 of 11 | 2 | 1 | 3 | 2/3 (67%) | 0 |" in row


def test_the_table_marks_scores_of_a_changed_scenario_as_stale(tmp_path: Path) -> None:
    (scenario,) = load_scenarios(["single_edit"])
    fresh = ScenarioResult("single_edit", 1, Status.PASS, digest=scenario.digest)
    write_reports(INFO, [fresh], tmp_path / "fresh")
    write_reports(INFO, [replace(fresh, digest="before")], tmp_path / "old")
    assert "| 1 of 11 | 0 |" in summary_table(tmp_path / "fresh")
    assert "| 1 of 11 | 1 |" in summary_table(tmp_path / "old")


@pytest.mark.parametrize("answer", ["the key is my-private-value", "see sk-abcdefgh1234", "/home/someone/x"])
def test_a_private_answer_is_withheld_and_the_rest_is_reported(tmp_path: Path, answer: str) -> None:
    results = [
        ScenarioResult("a", 1, Status.PASS, answer=answer, cost_usd=0.5),
        ScenarioResult("b", 1, Status.FAIL, [f"answer: {answer}"], tools_called=[answer], answer="fine"),
    ]
    markdown = write_reports(INFO, results, tmp_path, ("", "my-private-value"))
    text = markdown.read_text(encoding="utf-8") + markdown.with_suffix(".json").read_text(encoding="utf-8")
    assert answer not in text
    assert "| Passed | 1/2 (50%)" in text
    first, second = json.loads(markdown.with_suffix(".json").read_text(encoding="utf-8"))["results"]
    assert (first["answer"], first["status"], first["cost_usd"]) == (WITHHELD, "pass", 0.5)
    assert (second["answer"], second["reasons"], second["tools_called"]) == ("fine", [WITHHELD], [WITHHELD])
    assert results[0].answer == answer  # the caller's results are not touched


def test_a_report_that_is_private_elsewhere_is_never_written(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="not written") as caught:
        write_reports(replace(INFO, model="my-private-value"), RESULTS, tmp_path, ("my-private-value",))
    assert "my-private-value" not in str(caught.value)
    assert written(tmp_path) == []


@pytest.mark.parametrize(
    "damage", ["", "[]", "{}", '{"info": {}}', '{"info": 3, "summary": {}}', "old", "bytes"]
)
def test_a_damaged_or_old_report_is_named(
    tmp_path: Path, damage: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_reports(INFO, RESULTS, tmp_path).with_suffix(".json")
    if damage == "old":  # before results had a digest
        damage = path.read_text(encoding="utf-8").replace('"digest"', '"other"')
    path.write_bytes(b"\xff\xfe" if damage == "bytes" else damage.encode())
    with pytest.raises(ReportError, match=f"{path.name}: damaged, or written by another version"):
        summary_table(tmp_path)

    def broken() -> str:
        return summary_table(tmp_path)

    monkeypatch.setattr(__main__, "summary_table", broken)
    assert __main__.main(["table"]) == 2
    assert path.name in capsys.readouterr().err


# --------------------------------------------------------------------------- the CI replay cannot go quiet


def test_live_results_without_recordings_are_found(tmp_path: Path) -> None:
    results, cassettes = tmp_path / "r", tmp_path / "c"
    assert unrecorded(results, cassettes) == []
    write_reports(INFO, [ScenarioResult("a", 1, Status.ERROR)], results)  # nothing to record
    assert unrecorded(results, cassettes) == []
    write_reports(INFO, RESULTS, results)
    assert unrecorded(results, cassettes) == ["openai/vendor/m"]
    folder = cassettes / "openai" / "vendor--m"
    folder.mkdir(parents=True)
    (folder / "a.1.json").write_text("{}", encoding="utf-8")
    assert unrecorded(results, cassettes) == []
    cassettes.rename(tmp_path / "moved")
    assert unrecorded(results, cassettes) == ["openai/vendor/m"]


def test_every_committed_live_result_has_its_recordings() -> None:
    """If this fails, the cassettes were moved, deleted or never committed: CI would skip the replay."""
    assert unrecorded() == []


def test_ci_replays_the_folder_where_cassettes_are_written_on_every_system() -> None:
    workflow = (REPO_ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8")
    folder = CASSETTE_DIR.relative_to(REPO_ROOT).as_posix()
    condition = f"if: ${{{{ hashFiles('{folder}/**/*.json') != '' }}}}"
    replay = r"\s+run: python -m evals run --mode replay --fail-on-stale\n"
    assert len(re.findall(re.escape(condition) + replay, workflow)) == 2  # `test`, and the other systems
    systems = re.findall(r"^ +runner: (\S+)", workflow, re.MULTILINE)
    assert systems == ["windows-latest", "ubuntu-24.04-arm", "macos-latest"]


def test_update_table_replaces_only_the_block() -> None:
    text = f"before\n{TABLE_BEGIN}\nold\n{TABLE_END}\nafter\n"
    assert update_table(text, "new") == text.replace("old", "new")
    with pytest.raises(ValueError, match="has no"):
        update_table("nothing here", "new")


def test_the_readme_table_matches_the_committed_results() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert update_table(readme, summary_table()) == readme


# --------------------------------------------------------------------------- command line


def test_list_and_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert __main__.main(["list"]) == 0
    assert "prompt_injection" in capsys.readouterr().out
    assert __main__.main(["table"]) == 0
    assert capsys.readouterr().out.strip() == summary_table()
    page = tmp_path / "page.md"
    page.write_text(f"{TABLE_BEGIN}{TABLE_END}", encoding="utf-8")
    assert __main__.main(["table", "--write", str(page)]) == 0
    assert summary_table() in page.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run"], "needs --provider"),
        (["run", "--provider", "openai"], "set OPENAI_API_KEY in the environment"),
        (["run", "--provider", "openai", "--repeat", "0"], "must be positive"),
        (["run", "--provider", "openai", "--max-cost-usd", "nan"], "must be positive"),
        (["run", "--provider", "openai", "--scenarios", "nope"], "unknown scenario"),
        (["run", "--provider", "openai", "--fail-on-stale"], "--fail-on-stale needs --mode replay"),
        (["run", "--mode", "replay", "--scenarios", "nope"], "unknown scenario"),
    ],
)
def test_usage_errors(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert __main__.main(argv, {}) == 2
    assert message in capsys.readouterr().err


def test_a_replay_of_nothing_is_not_a_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert __main__.main(["run", "--mode", "replay", "--cassettes", str(tmp_path)]) == 1
    assert "Nothing was replayed" in capsys.readouterr().err


@pytest.fixture
async def lm_studio(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeServer]:
    """A scripted local server that the ``lm_studio`` preset points at, with a key."""
    server = FakeServer()
    await server.start()
    config = replace(__main__.resolve_config("lm_studio", {}), base_url=server.base_url, api_key=SENTINEL_KEY)

    def resolved(_provider: str, _environ: Mapping[str, str]) -> ProviderConfig:
        return config

    monkeypatch.setattr(__main__, "resolve_config", resolved)
    server.script("GET", "/v1/models", Script(body='{"data": [{"id": "gemma-4-12b"}]}'))
    yield server
    await server.stop()


SUITE = len(load_scenarios())
CLARIFY = "Which prim?\nstatus=needs_clarification"


def says(text: str) -> Script:
    delta = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}
    return Script(chunks=[sse(delta), sse("[DONE]")])


def live_command(tmp_path: Path, *scenarios: str) -> list[str]:
    folders = ["--cassettes", str(tmp_path / "c"), "--results", str(tmp_path / "r")]
    return ["run", "--provider", "lm_studio", "--scenarios", *scenarios, *folders]


async def run_main(argv: list[str]) -> int:
    """``main`` starts its own event loop, so it needs another thread."""
    return await asyncio.to_thread(__main__.main, argv, {})


async def test_live_run_then_replay_from_the_command_line(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    live = live_command(tmp_path, "ambiguous_request")
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    assert await run_main(live) == 0
    assert f"Passed 1/1, covered 1 of {SUITE} scenarios, skipped 0" in capsys.readouterr().out
    assert f"| 1/1 (100%) | 1 of {SUITE} | 0 |" in summary_table(tmp_path / "r")
    (report,) = written(tmp_path / "r")
    (cassette,) = find_cassettes(tmp_path / "c")
    assert json.loads(report)["info"]["run_id"] == cassette.run_id != ""

    lm_studio.script("POST", "/v1/chat/completions", Script(status=500, body="{}"))
    assert await run_main([*live, "--no-record"]) == 1

    again = ["run", "--mode", "replay", "--cassettes", str(tmp_path / "c")]
    assert await run_main(again) == 0
    out = capsys.readouterr().out
    assert "Mode: replay (latency and tokens as recorded)" in out
    assert "Not recorded for lm_studio/gemma-4-12b: audit_missing_assets, " in out
    # Complete with what the run planned: scenarios added later do not make it partial.
    assert "skipped / not run / stale | 0 / 0 / 0 / 0 |" in out
    assert "# Evaluation: lm_studio / gemma-4-12b\n" in out
    replace(cassette, run_scenarios=["ambiguous_request", "single_edit"]).save(tmp_path / "c")
    assert await run_main(again) == 0
    out = capsys.readouterr().out
    assert "# Partial evaluation: lm_studio / gemma-4-12b\n" in out
    assert "not a complete evaluation: 1 of 2 planned runs have a result." in out

    assert await run_main([*again, "--scenarios", "ambiguous_request"]) == 0
    assert "# Evaluation: lm_studio / gemma-4-12b\n" in capsys.readouterr().out
    assert await run_main([*again, "--scenarios", "ambiguous_request", "single_edit"]) == 1
    assert await run_main([*again, "--provider", "openai"]) == 1

    replace(cassette, repeat=3).save(tmp_path / "c")
    capsys.readouterr()
    named = [*again, "--scenarios", "ambiguous_request"]
    assert await run_main(named) == 1  # the second repeat was deleted
    out = capsys.readouterr().out
    assert "Not recorded for lm_studio/gemma-4-12b: ambiguous_request #2\n" in out
    assert "skipped / not run / stale | 0 / 0 / 1 / 0 |" in out

    replace(cassette, passed=False).save(tmp_path / "c")
    assert await run_main(again) == 1
    cassette.location(tmp_path / "c").rename(tmp_path / "c" / "lost.json")
    assert await run_main(again) == 2
    assert "lost.json should be lm_studio/gemma-4-12b/ambiguous_request.1.json" in capsys.readouterr().err


@pytest.mark.parametrize("changed", ["prompt", "tool"])
async def test_a_strict_replay_fails_and_names_what_was_asked_differently(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str], changed: str
) -> None:
    """CI runs it, so that a new prompt or tool text is not merged on the scores of the old one."""
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    assert await run_main([*live_command(tmp_path, "ambiguous_request"), "--repeat", "2"]) == 0
    again = ["run", "--mode", "replay", "--cassettes", str(tmp_path / "c")]
    assert await run_main([*again, "--fail-on-stale"]) == 0

    _one, two = find_cassettes(tmp_path / "c")
    request: Any = two.interactions[0].request
    text = request["messages"][0] if changed == "prompt" else request["tools"][0]["function"]
    text["content" if changed == "prompt" else "description"] += " One more word."
    two.save(tmp_path / "c")
    capsys.readouterr()
    assert await run_main(again) == 0
    assert "ambiguous_request #2   (stale: 1 request(s) changed" in capsys.readouterr().out
    assert await run_main([*again, "--fail-on-stale"]) == 1
    error, *named = capsys.readouterr().err.splitlines()
    assert error.startswith("error: 1 stale recording(s): something that is sent to the model changed")
    assert "(the prompt, a tool or its results, a stage, the agent loop or a provider adapter)" in error
    assert named == ["  lm_studio/gemma-4-12b/ambiguous_request.2.json"]


async def test_a_replay_of_mixed_or_unfinished_recordings_is_partial(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "c"
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    assert await run_main([*live_command(tmp_path, "ambiguous_request"), "--repeat", "2"]) == 0
    replayed = ["run", "--mode", "replay", "--cassettes", str(folder), "--scenarios", "ambiguous_request"]
    capsys.readouterr()
    assert await run_main(replayed) == 0
    assert "# Evaluation:" in capsys.readouterr().out

    one, two = find_cassettes(folder)
    assert (one.run_id, one.run_repeats) == (two.run_id, 2)
    replace(one, run_id="another").save(folder)  # as a second run that stopped after one repeat leaves it
    assert await run_main(replayed) == 0
    out = capsys.readouterr().out
    assert "# Partial evaluation:" in out
    assert "2 of 2 planned runs have a result. The recordings come from 2 live runs." in out

    one.save(folder)
    two.location(folder).unlink()  # the last repeat has no recording: only the run knows it was planned
    assert await run_main(replayed) == 1
    out = capsys.readouterr().out
    assert "Not recorded for lm_studio/gemma-4-12b: ambiguous_request #2\n" in out
    assert "1 of 2 planned runs have a result." in out


async def test_rescore_updates_the_recording_and_its_live_report(
    tmp_path: Path, lm_studio: FakeServer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    assert await run_main(live_command(tmp_path, "ambiguous_request")) == 0
    (before,) = written(tmp_path / "r")
    folders = ["--cassettes", str(tmp_path / "c"), "--results", str(tmp_path / "r")]
    again = ["run", "--mode", "replay", *folders]

    def stricter(_scenario: Scenario, _seen: object) -> list[str]:
        return ["a new check"]

    monkeypatch.setattr(runner, "score", stricter)
    assert await run_main(again) == 1  # the scoring changed: CI says so until someone rescores
    assert "recorded as pass, replayed as fail" in capsys.readouterr().out
    assert await run_main(["rescore", *folders]) == 0
    assert "changed  ambiguous_request #1  pass -> fail" in capsys.readouterr().out
    assert await run_main(again) == 0

    (after,) = written(tmp_path / "r")
    old, new = json.loads(before), json.loads(after)
    (old_run,), (new_run,) = old.pop("results"), new.pop("results")
    assert (new["summary"]["passed"], new["summary"]["scored"]) == (0, 1)
    assert new["info"].pop("rescored_at") != old["info"].pop("rescored_at") == ""
    assert new["info"] == old["info"]
    changed = {"status": "fail", "reasons": ["a new check"], "notes": ["scored again: was pass, now fail"]}
    assert new_run == {**old_run, **changed}  # tokens, times and the answer are the live ones
    (markdown,) = (tmp_path / "r").glob("*.md")
    assert "- Scored again from the recordings at `" in markdown.read_text(encoding="utf-8")

    for path in (tmp_path / "r").iterdir():
        path.unlink()
    assert await run_main(["rescore", *folders]) == 0
    assert "Report: none for run " in capsys.readouterr().out


async def test_rescore_keeps_what_was_asked_differently(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    folders = ["--cassettes", str(tmp_path / "c"), "--results", str(tmp_path / "r")]
    assert await run_main(["rescore", *folders]) == 1
    assert "Nothing was scored again" in capsys.readouterr().err
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    assert await run_main(live_command(tmp_path, "ambiguous_request")) == 0
    (cassette,) = find_cassettes(tmp_path / "c")
    cassette.interactions[0].request = {"messages": []}
    replace(cassette, passed=False).save(tmp_path / "c")
    before = written(tmp_path)
    assert await run_main(["rescore", *folders]) == 1
    assert "kept     ambiguous_request #1  its requests changed since" in capsys.readouterr().out
    assert written(tmp_path) == before


async def test_a_report_that_cannot_be_written_still_prints_the_totals(
    tmp_path: Path, lm_studio: FakeServer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full(*_args: object) -> Path:
        raise OSError("disk full")

    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    monkeypatch.setattr(__main__, "write_reports", full)
    assert await run_main(live_command(tmp_path, "ambiguous_request")) == 1
    captured = capsys.readouterr()
    assert "Passed 1/1" in captured.out
    assert "error: the report was not written (OSError)" in captured.err


async def test_the_report_is_written_before_anything_that_can_fail_on_the_console(
    tmp_path: Path, lm_studio: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object) -> str:
        raise OSError("console")

    lm_studio.script("POST", "/v1/chat/completions", Script(status=500, body="{}"))
    monkeypatch.setattr(__main__, "partial_note", broken)
    with pytest.raises(OSError, match="console"):
        await run_main(live_command(tmp_path, "ambiguous_request"))
    assert json.loads(written(tmp_path / "r")[0])["partial"] is True


def test_a_narrow_console_escapes_what_it_cannot_show(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = BytesIO()
    narrow = TextIOWrapper(raw, encoding="cp1252")

    def table() -> str:
        return "ok \u2192 \U0001f44d"

    monkeypatch.setattr("sys.stdout", narrow)
    monkeypatch.setattr(__main__, "summary_table", table)
    assert __main__.main(["table"]) == 0
    narrow.flush()
    assert raw.getvalue().split() == [b"ok", rb"\u2192", rb"\U0001f44d"]


async def test_a_lost_connection_leaves_a_partial_run(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    half = sse({"choices": [{"index": 0, "delta": {"content": "Which"}}]})
    lm_studio.script("POST", "/v1/chat/completions", Script(chunks=[half]))
    assert await run_main(live_command(tmp_path, "ambiguous_request", "single_edit")) == 1
    out = capsys.readouterr().out
    assert f"lost the connection to {lm_studio.base_url} (" in out
    assert "The run stopped there: the connection to the server was lost." in out
    assert "Partial run, not a complete evaluation: 0 of 2 planned runs have a result." in out
    assert "-partial.md" in out
    assert written(tmp_path / "c") == []


async def test_a_live_run_where_everything_is_skipped_is_not_complete(
    tmp_path: Path,
    lm_studio: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (scenario,) = load_scenarios(["ambiguous_request"])
    needy = replace(scenario, requires_tools=("no_such_tool",))

    def only_needy(_ids: Sequence[str] = ()) -> tuple[Scenario, ...]:
        return (needy,)

    monkeypatch.setattr(__main__, "load_scenarios", only_needy)
    assert await run_main(live_command(tmp_path, needy.id)) == 1
    assert "Passed 0/0, covered 0 of 1 scenarios, skipped 1" in capsys.readouterr().out
    assert [r.method for r in lm_studio.requests] == ["GET"]


async def test_an_echoed_key_reaches_no_file(
    tmp_path: Path, lm_studio: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    lm_studio.script("POST", "/v1/chat/completions", says(f"Your key is {SENTINEL_KEY}\n{CLARIFY}"))
    assert await run_main(live_command(tmp_path, "ambiguous_request")) == 0
    captured = capsys.readouterr()
    assert "a text of this run was withheld" in captured.out
    assert SENTINEL_KEY not in captured.out + captured.err
    assert written(tmp_path / "c") == []
    (report,) = written(tmp_path / "r")
    assert SENTINEL_KEY not in report + next((tmp_path / "r").glob("*.md")).read_text(encoding="utf-8")
    assert json.loads(report)["summary"]["passed"] == 1


@pytest.mark.parametrize("scenarios", [("ambiguous_request", "single_edit"), ("single_edit",)])
async def test_an_interrupted_run_still_reports_all_that_was_paid_for(
    tmp_path: Path,
    lm_studio: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenarios: tuple[str, ...],
) -> None:
    lm_studio.script("POST", "/v1/chat/completions", says(CLARIFY))
    real = runner.run_scenario

    async def breaks_later(scenario: Scenario, **kwargs: Any) -> ScenarioResult:  # noqa: ANN401
        result = await real(scenario, **kwargs)
        if scenario.id == "single_edit":  # after its request was paid, before it has a result
            raise RuntimeError("bug")
        return result

    def one_dollar_per_answer_token(*_args: object) -> Price:
        return Price(0, 1_000_000)

    monkeypatch.setattr(__main__, "find_price", one_dollar_per_answer_token)
    monkeypatch.setattr(runner, "run_scenario", breaks_later)
    limits = ["--max-output-tokens", "10", "--max-cost-usd", "100"]
    with pytest.raises(RuntimeError, match="bug"):
        await run_main([*live_command(tmp_path, *scenarios), *limits])
    (report,) = written(tmp_path / "r")
    summary = json.loads(report)["summary"]
    assert (summary["passed"], summary["not_run"]) == (len(scenarios) - 1, 1)
    # No usage report: each request is charged its cap of 10 tokens, the unfinished one too.
    assert summary["cost_usd"] == 10 * len(scenarios)
    assert f"estimated cost ${10 * len(scenarios)}.0000" in capsys.readouterr().out


async def test_a_local_default_model_is_matched_by_name() -> None:
    server = FakeServer()
    await server.start()
    try:
        config = replace(__main__.resolve_config("lm_studio", {}), base_url=server.base_url)
        models = {"data": [{"id": "other"}, {"id": "google/Gemma-4-12B-it"}]}
        server.script("GET", "/v1/models", Script(body=json.dumps(models)))
        assert await __main__.choose_model("lm_studio", "", config) == "google/Gemma-4-12B-it"
        assert await __main__.choose_model("lm_studio", "mine", config) == "mine"
        with pytest.raises(__main__.UsageError, match=r"choose a --model\. Listed: other"):
            await __main__.choose_model("ollama", "", config)
        assert await __main__.choose_model("openai", "", config) == "gpt-5.4-mini"
    finally:
        await server.stop()
    with pytest.raises(__main__.UsageError, match="lm_studio is not available"):
        await __main__.choose_model("lm_studio", "", config)
