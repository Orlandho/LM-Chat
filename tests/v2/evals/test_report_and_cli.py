# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Metric arithmetic, reports, the README table and the command line."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from evals import REPO_ROOT, __main__
from evals.metering import RequestMetrics
from evals.report import (
    PENDING,
    TABLE_BEGIN,
    TABLE_END,
    RunInfo,
    percentile,
    summarize,
    summary_table,
    to_markdown,
    update_table,
    wilson,
    write_reports,
)
from evals.runner import ScenarioResult, Status, find_cassettes
from orlandodorival.lm_chat.providers import ProviderConfig

from ..providers.fake_server import FakeServer, Script, sse

INFO = RunInfo("live", "openai", "vendor/m", "2026-12-21", "abc1234", 1, 1.0, 4096, 6, "https://x (checked)")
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
    text = to_markdown(INFO, RESULTS)
    assert "| Passed | 1/2 (50%), 95% interval 9% to 91% |" in text
    assert "| Provider errors / skipped / not run | 1 / 1 / 2 |" in text
    assert "| Schema-valid tool calls | 2/3 (67%) |" in text
    assert "30 / 10 (1 of 3 requests reported no usage)" in text
    assert "scene: x \\| y &lt;z> |" in text


def test_a_report_without_data_says_so() -> None:
    text = to_markdown(INFO, [])
    assert "| Passed | n/a, 95% interval 0% to 100% |" in text
    assert "| Time to first token, p50 / p95 | n/a / n/a |" in text


def test_reports_never_overwrite_each_other(tmp_path: Path) -> None:
    first, second = write_reports(INFO, RESULTS, tmp_path), write_reports(INFO, [], tmp_path)
    assert (first.name, second.name) == (
        "2026-12-21-openai-vendor--m.md",
        "2026-12-21-openai-vendor--m-2.md",
    )
    data = json.loads(first.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["summary"]["passed"] == 1
    assert data["results"][0]["status"] == "pass"


def test_summary_table_lists_live_runs_only(tmp_path: Path) -> None:
    assert summary_table(tmp_path) == PENDING
    write_reports(replace(INFO, mode="replay", date="2026-12-20"), RESULTS, tmp_path)
    assert summary_table(tmp_path) == PENDING
    write_reports(INFO, RESULTS, tmp_path)
    *_, row = summary_table(tmp_path).splitlines()
    assert row.startswith("| [2026-12-21](evals/results/2026-12-21-openai-vendor--m.md) | openai | vendor/m ")
    assert "| 1/2 (50%) | 3 | 2/3 (67%) | 0 |" in row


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
        (["run", "--mode", "replay", "--scenarios", "nope"], "unknown scenario"),
    ],
)
def test_usage_errors(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert __main__.main(argv, {}) == 2
    assert message in capsys.readouterr().err


def test_replay_without_cassettes_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert __main__.main(["run", "--mode", "replay", "--cassettes", str(tmp_path)]) == 0
    assert "no live run has been recorded yet" in capsys.readouterr().out


async def test_live_run_then_replay_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeServer()
    await server.start()
    config = replace(__main__.resolve_config("lm_studio", {}), base_url=server.base_url)

    def resolved(_provider: str, _environ: Mapping[str, str]) -> ProviderConfig:
        return config

    monkeypatch.setattr(__main__, "resolve_config", resolved)
    folders = ["--cassettes", str(tmp_path / "c"), "--results", str(tmp_path / "r")]
    live = ["run", "--provider", "lm_studio", "--scenarios", "ambiguous_request", *folders]
    server.script("GET", "/v1/models", Script(body='{"data": [{"id": "gemma-4-12b"}]}'))
    delta = {"choices": [{"index": 0, "delta": {"content": "Which prim?"}, "finish_reason": "stop"}]}
    server.script("POST", "/v1/chat/completions", Script(chunks=[sse(delta), sse("[DONE]")]))
    try:  # main() starts its own event loop, so it needs another thread
        assert await asyncio.to_thread(__main__.main, live, {}) == 0
        assert "Passed 1/1, estimated cost $0.0000" in capsys.readouterr().out
        assert "| 1/1 (100%) |" in summary_table(tmp_path / "r")

        server.script("POST", "/v1/chat/completions", Script(status=500, body="{}"))
        assert await asyncio.to_thread(__main__.main, [*live, "--no-record"], {}) == 1
    finally:
        await server.stop()

    again = ["run", "--mode", "replay", *folders]
    assert await asyncio.to_thread(__main__.main, again) == 0
    assert "Mode: replay (latency and tokens as recorded)" in capsys.readouterr().out

    (cassette,) = find_cassettes(tmp_path / "c")
    cassette.passed = False
    cassette.save(tmp_path / "c")
    assert await asyncio.to_thread(__main__.main, again) == 1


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
