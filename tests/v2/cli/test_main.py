# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.main.main`` end to end: real usd-core, real agent loop, scripted provider, fake terminal.

Acceptance rules: a WRITE needs approval; without a terminal it is DENIED; approved
changes are undone as one turn; the stage file changes only on ``--save``,
``--save-as`` or ``/save``; ``run_python`` exists only with ``--enable-run-python``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from orlandodorival.lm_chat.cli import main as cli_main
from orlandodorival.lm_chat.cli.console import EXIT_ERROR, EXIT_OK, EXIT_USAGE
from orlandodorival.lm_chat.cli.main import main
from orlandodorival.lm_chat.domain import ConfigError, JsonObject
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig

from ..agent.fakes import FakeProvider, error_round, text_round, tool_round
from .helpers import (
    CRATE,
    CREATE_CRATE,
    EDIT_SUBLAYER,
    apply_call,
    copy_example,
    factory_for,
    layered_stage,
    offered_tools,
    write_settings,
)


class Terminal(io.StringIO):
    """Typed input that reports itself as a terminal."""

    def isatty(self) -> bool:
        return True


class Run:
    """One ``main`` run with captured streams."""

    def __init__(self, tmp_path: Path, provider: FakeProvider, *, stdin: io.StringIO | None = None) -> None:
        self.stage = copy_example(tmp_path)
        self.original = self.stage.read_text(encoding="utf-8")
        self.settings = write_settings(tmp_path / "settings.json")
        self.provider = provider
        self.stdin = stdin if stdin is not None else io.StringIO()
        self.out = io.StringIO()
        self.err = io.StringIO()
        self.code: int | None = None

    def __call__(self, *args: str) -> int:
        argv = ["--stage", str(self.stage), "--settings", str(self.settings), *args]
        self.code = main(
            argv,
            stdin=self.stdin,
            stdout=self.out,
            stderr=self.err,
            environ={},
            provider_factory=factory_for(self.provider),
        )
        return self.code

    @property
    def untouched(self) -> bool:
        return self.stage.read_text(encoding="utf-8") == self.original

    def json_lines(self) -> list[JsonObject]:
        return [json.loads(line) for line in self.out.getvalue().splitlines()]


def _crate_turn(answer: str = "Done.") -> FakeProvider:
    return FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), text_round(answer))


def test_without_a_terminal_a_write_is_denied_and_the_file_is_untouched(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn("I could not add it."))

    assert run("--prompt", "Add a crate") == EXIT_OK

    assert run.untouched
    assert "I could not add it." in run.out.getvalue()
    assert "-> apply_scene_ops" not in run.out.getvalue()  # a denied call never starts
    assert "<- apply_scene_ops error: Denied by the user" in run.out.getvalue()
    assert "[approval] apply_scene_ops (WRITE)" in run.err.getvalue()
    assert "denied: stdin is not a terminal" in run.err.getvalue()
    assert "stage changes: denied (stdin is not a terminal)" in run.err.getvalue()
    assert "key: none" in run.err.getvalue()


def test_approve_writes_and_save_as_write_another_file(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn())
    out = tmp_path / "out.usda"

    assert run("--prompt", "Add a crate", "--approve-writes", "--save-as", str(out)) == EXIT_OK

    assert run.untouched
    assert CRATE.rsplit("/", 1)[1] in out.read_text(encoding="utf-8")
    assert f"Saved the stage to {out.resolve()}" in run.err.getvalue()


def test_save_writes_the_changes_back_to_the_stage_file(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn())

    assert run("--prompt", "Add a crate", "--approve-writes", "--save") == EXIT_OK

    assert not run.untouched
    assert 'def Cube "Crate"' in run.stage.read_text(encoding="utf-8")


def test_save_without_changes_does_not_write(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(text_round("Nothing to do.")))

    assert run("--prompt", "Describe the scene", "--save") == EXIT_OK

    assert run.untouched
    assert "No unsaved changes" in run.err.getvalue()


def test_unsaved_changes_are_reported_and_dropped(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn())

    assert run("--prompt", "Add a crate", "--approve-writes") == EXIT_OK

    assert run.untouched
    assert "The changes were not saved" in run.err.getvalue()


def test_deny_all_denies_even_on_a_terminal(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn(), stdin=Terminal("y\n"))

    assert run("--prompt", "Add a crate", "--deny-all", "--save") == EXIT_OK

    assert run.untouched
    assert "[denied: --deny-all]" in run.err.getvalue()


def test_prompts_run_in_order_and_share_the_history(tmp_path: Path) -> None:
    provider = FakeProvider(text_round("first answer"), text_round("second answer"))
    run = Run(tmp_path, provider)

    assert run("--prompt", "one", "--prompt", "two") == EXIT_OK

    assert run.out.getvalue().index("first answer") < run.out.getvalue().index("second answer")
    second = [m.content for m in provider.requests[1].messages]
    assert second[1:] == ["one", "first answer", "two"]


def test_run_python_is_offered_only_when_enabled(tmp_path: Path) -> None:
    plain = FakeProvider(text_round("hi"))
    run = Run(tmp_path, plain)
    run("--prompt", "hi")
    assert "run_python" not in offered_tools(plain)
    assert "run_python: off (--enable-run-python)" in run.err.getvalue()

    enabled = FakeProvider(text_round("hi"))
    run = Run(tmp_path, enabled)
    run("--prompt", "hi", "--enable-run-python")
    assert offered_tools(enabled)[-1] == "run_python"
    assert "run_python: on (asks every call)" in run.err.getvalue()


def test_save_reports_edits_in_other_layers_as_not_saved(tmp_path: Path) -> None:
    provider = FakeProvider(
        tool_round(("p1", "run_python", json.dumps({"code": EDIT_SUBLAYER}))), text_round("ok")
    )
    run = Run(tmp_path, provider, stdin=Terminal("y\n"))
    run.stage = layered_stage(tmp_path)
    base = tmp_path / "base.usda"
    before = base.read_bytes()

    assert run("--prompt", "resize", "--enable-run-python", "--save") == EXIT_ERROR

    assert base.read_bytes() == before
    assert "Not saved: edits made by run_python in other layers" in run.err.getvalue()
    assert str(base.resolve()) in run.err.getvalue()
    assert "No unsaved changes" not in run.err.getvalue()


def test_run_python_without_a_terminal_is_denied_even_with_approve_writes(tmp_path: Path) -> None:
    code = json.dumps({"code": "print('ran')"})
    provider = FakeProvider(tool_round(("p1", "run_python", code)), text_round("ok"))
    run = Run(tmp_path, provider)

    assert run("--prompt", "run it", "--enable-run-python", "--approve-writes", "--json") == EXIT_OK

    approvals = [line for line in run.json_lines() if line["type"] == "approval"]
    assert approvals == [
        {
            "type": "approval",
            "call_id": "p1",
            "tool": "run_python",
            "effect": "external",
            "decision": "denied",
            "source": "no_terminal",
        }
    ]
    result = next(line for line in run.json_lines() if line["type"] == "tool_call_finished")
    assert result["is_error"] is True
    assert str(result["content"]).startswith("Denied by the user")


def test_json_output_is_one_object_per_line(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn("Added."))
    out = tmp_path / "out.usda"

    assert run("--prompt", "Add a crate", "--approve-writes", "--json", "--save-as", str(out)) == EXIT_OK

    lines = run.json_lines()
    types = [line["type"] for line in lines]
    assert types[0] == "session"
    assert lines[0]["model"] == "m-1"
    assert lines[0]["approvals"] == "approve-writes"
    assert lines[0]["interactive"] is False
    assert "apply_scene_ops" in str(lines[0]["tools"])
    for expected in ("round_started", "tool_call_started", "approval", "tool_call_finished", "text_delta"):
        assert expected in types
    finished = next(line for line in lines if line["type"] == "turn_finished")
    assert finished == {"type": "turn_finished", "reason": "completed", "answer": "Added.", "error": None}
    assert lines[-1] == {
        "type": "saved",
        "message": f"Saved the stage to {out.resolve()}",
        "path": str(out.resolve()),
    }
    assert "LM-Chat CLI" in run.err.getvalue()


def test_provider_error_exits_with_1(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(error_round("boom")))

    assert run("--prompt", "hi", "--save") == EXIT_ERROR

    assert "[provider error (server): boom]" in run.err.getvalue()
    assert run.untouched


def test_provider_error_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(error_round("boom")))

    assert run("--prompt", "hi", "--json") == EXIT_ERROR

    finished = next(line for line in run.json_lines() if line["type"] == "turn_finished")
    assert finished["reason"] == "provider_error"
    assert finished["error"] == {"kind": "server", "message": "boom", "status": 500}


def test_start_failure_exits_with_1(tmp_path: Path) -> None:
    stage = copy_example(tmp_path)
    err = io.StringIO()

    def broken(_config: ProviderConfig) -> ChatProvider:
        raise ConfigError("no usable key")

    code = main(
        ["--stage", str(stage), "--settings", str(write_settings(tmp_path / "s.json")), "--prompt", "hi"],
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=err,
        environ={},
        provider_factory=broken,
    )

    assert code == EXIT_ERROR
    assert "could not start the agent: no usable key" in err.getvalue()


def test_repl_with_approval_undo_and_save(tmp_path: Path) -> None:
    script = "\n".join(["Add a crate", "y", "/save", "/undo", "/undo", "/help", "/bogus", "", "/quit"]) + "\n"
    run = Run(tmp_path, _crate_turn("Added it."), stdin=Terminal(script))

    assert run() == EXIT_OK

    err = run.err.getvalue()
    assert "Type a request" in err
    assert "Approve? [y]es / [N]o / [a]ll stage changes this session: " in err
    assert "Added it." in run.out.getvalue()
    assert "-> apply_scene_ops [write]" in run.out.getvalue()
    assert "<- apply_scene_ops ok:" in run.out.getvalue()
    assert 'def Cube "Crate"' in run.stage.read_text(encoding="utf-8")  # /save wrote it
    assert "Reverted the last turn" in err
    assert "Nothing to undo." in err
    assert "/save [FILE]" in err
    assert "Unknown command /bogus" in err
    assert "The changes were not saved" in err  # the undo after /save is not saved


def test_repl_save_to_a_named_file_and_end_of_input(tmp_path: Path) -> None:
    out = tmp_path / "named.usda"
    run = Run(tmp_path, _crate_turn(), stdin=Terminal(f"Add a crate\na\n/save {out}\n"))

    assert run() == EXIT_OK

    assert run.untouched
    assert 'def Cube "Crate"' in out.read_text(encoding="utf-8")


def test_repl_save_failure_is_reported(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "x.usda"
    run = Run(tmp_path, FakeProvider(), stdin=Terminal(f"/save {missing}\n/quit\n"))

    assert run() == EXIT_OK

    assert "does not exist" in run.err.getvalue()


@pytest.mark.parametrize(
    "args",
    [
        ["--prompt", ""],
        ["--save", "--save-as", "x.usda"],
        ["--approve-writes", "--deny-all"],
        ["--max-rounds", "0"],
        ["--max-rounds", "many"],
        ["--provider", "nosuch"],
    ],
)
def test_usage_errors_exit_with_2(tmp_path: Path, args: list[str]) -> None:
    run = Run(tmp_path, FakeProvider())

    assert run(*args) == EXIT_USAGE

    assert "lmchat: error:" in run.err.getvalue()


def test_missing_stage_and_save_as_folder_are_usage_errors(tmp_path: Path) -> None:
    err = io.StringIO()
    assert main(["--stage", str(tmp_path / "nope.usda")], stdout=io.StringIO(), stderr=err) == EXIT_USAGE
    assert "--stage: no such file" in err.getvalue()

    run = Run(tmp_path, FakeProvider())
    assert run("--save-as", str(tmp_path / "no" / "out.usda")) == EXIT_USAGE
    assert "--save-as: the folder" in run.err.getvalue()

    assert main([], stdout=io.StringIO(), stderr=io.StringIO()) == EXIT_USAGE


def test_help_goes_to_stdout() -> None:
    out = io.StringIO()
    assert main(["--help"], stdout=out, stderr=io.StringIO()) == EXIT_OK
    assert "--approve-writes" in out.getvalue()
    assert "exit codes:" in out.getvalue()


def test_missing_usd_core_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_pxr(_path: object) -> object:
        raise ModuleNotFoundError("No module named 'pxr'", name="pxr")

    monkeypatch.setattr(cli_main, "open_stage", no_pxr)
    run = Run(tmp_path, FakeProvider())

    assert run("--prompt", "hi") == EXIT_ERROR
    assert "usd-core is not installed" in run.err.getvalue()


def test_other_missing_modules_are_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_path: object) -> object:
        raise ModuleNotFoundError("No module named 'other'", name="other")

    monkeypatch.setattr(cli_main, "open_stage", broken)
    with pytest.raises(ModuleNotFoundError):
        Run(tmp_path, FakeProvider())("--prompt", "hi")
