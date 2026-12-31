# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.main.main`` end to end: real usd-core, real agent loop, scripted provider, fake terminal.

Acceptance rules: a WRITE needs approval; without a terminal it is DENIED; approved
changes are undone as one turn; the stage file changes only on ``--save``,
``--save-as`` or ``/save``; ``run_python`` exists only where somebody can approve the code, on a
terminal, or with ``--enable-run-python``.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import signal
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import CutBy, HistoryShortened
from orlandodorival.lm_chat.agent.events import CUT_TEXTS, LONGEST_ANSWER, UNSENT_TEXT, shortened_text
from orlandodorival.lm_chat.app.activity import ACTIVITY_LOGGER
from orlandodorival.lm_chat.app.slow_answer import SlowAnswers
from orlandodorival.lm_chat.cli import main as cli_main
from orlandodorival.lm_chat.cli.console import (
    EXIT_ERROR,
    EXIT_INCOMPLETE,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
)
from orlandodorival.lm_chat.cli.main import main
from orlandodorival.lm_chat.cli.session import headless_system_prompt
from orlandodorival.lm_chat.domain import (
    ConfigError,
    Done,
    FinishReason,
    JsonObject,
    Message,
    ProviderError,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    TextDelta,
)
from orlandodorival.lm_chat.providers import ChatProvider, ModelInfo, ProviderConfig
from orlandodorival.lm_chat.tools.mcp import kill_all_now

from ..agent.fakes import FakeProvider, Script, error_round, text_round, tool_round
from ..tools.test_mcp import SERVER as MCP_SERVER
from .helpers import (
    CRATE,
    CREATE_CRATE,
    CREATE_LID,
    EDIT_SUBLAYER,
    FORMATS,
    apply_call,
    copy_example,
    factory_for,
    layered_stage,
    offered_tools,
    on_disk,
    sample_stage,
    write_settings,
)

CRATE_DEF = 'def Cube "Crate"'
LAMP, LAMP_INTENSITY = "/World/Lighting/WorkstationLight", 25000  # as in the example stage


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
        self.err = Terminal() if isinstance(self.stdin, Terminal) else io.StringIO()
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
    assert "<- apply_scene_ops error: Denied automatically" in run.out.getvalue()
    assert "[approval] apply_scene_ops (WRITE)" in run.err.getvalue()
    assert "denied: stdin or stderr is not a terminal" in run.err.getvalue()
    assert "stage changes: denied (stdin or stderr is not a terminal)" in run.err.getvalue()
    assert "key: none" in run.err.getvalue()


def test_the_question_says_what_the_value_was_before(tmp_path: Path) -> None:
    """The second batch is asked about after the first one was made."""
    lamp = {"action": "set_attribute", "path": LAMP, "name": "inputs:intensity"}
    batches = [apply_call(f"c{value}", {**lamp, "value": value}, {**lamp, "value": 1}) for value in (3000, 7)]
    provider = FakeProvider(*map(tool_round, batches), text_round("Dimmed."))
    run = Run(tmp_path, provider, stdin=Terminal("y\nn\n"))

    assert run("--prompt", "Dim the light") == EXIT_OK

    lines = run.err.getvalue().splitlines()
    at = [index for index, line in enumerate(lines) if line.startswith("[approval]")]
    assert [lines[index + 1 : index + 4] for index in at] == [
        [
            "  2 scene op(s), applied all or nothing as one undo step:",
            f"  1. Set {LAMP}: inputs:intensity {old} -> {new}",
            f"  2. Set {LAMP}: inputs:intensity {new} -> 1",
        ]
        for old, new in ((LAMP_INTENSITY, 3000), (1, 7))
    ]


def test_the_rule_for_no_window_does_not_approve_for_the_command_line(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn("I could not add it."))
    write_settings(run.settings, approval_without_window="approve-writes")

    assert run("--prompt", "Add a crate", "--save") == EXIT_OK

    assert run.untouched
    assert "denied: stdin or stderr is not a terminal" in run.err.getvalue()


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


def test_a_repeat_of_a_denied_call_is_not_shown_as_a_new_decision(tmp_path: Path) -> None:
    repeats = [tool_round(apply_call(f"c{i}", CREATE_CRATE)) for i in (1, 2, 3)]
    refusal = "Denied automatically: the user already denied this same call in this turn"

    text = Run(tmp_path, FakeProvider(*repeats, text_round("Not added.")), stdin=Terminal("Add\nn\n/quit\n"))
    assert text() == EXIT_OK
    assert text.untouched
    assert text.err.getvalue().count("Approve ") == 1
    assert text.err.getvalue().count("[denied]") == 1
    assert text.out.getvalue().count("<- apply_scene_ops error: Denied by the user") == 1
    assert text.out.getvalue().count(f"<- apply_scene_ops error: {refusal}") == 2
    assert text.out.getvalue().count("The tool call was not executed.") == 2  # only its end is cut

    as_json = Run(tmp_path, FakeProvider(*repeats, text_round("Not added.")), stdin=Terminal("n\n"))
    assert as_json("--prompt", "Add", "--json") == EXIT_OK
    lines = as_json.json_lines()
    decisions = [(x["call_id"], x["decision"], x["source"]) for x in lines if x["type"] == "approval"]
    assert decisions == [("c1", "denied", "user")]
    ends = {x["call_id"]: str(x["content"]) for x in lines if x["type"] == "tool_call_finished"}
    assert [ends[call_id].startswith(refusal) for call_id in ("c1", "c2", "c3")] == [False, True, True]


def test_prompts_run_in_order_and_share_the_history(tmp_path: Path) -> None:
    provider = FakeProvider(text_round("first answer"), text_round("second answer"))
    run = Run(tmp_path, provider)

    assert run("--prompt", "one", "--prompt", "two") == EXIT_OK

    assert run.out.getvalue().index("first answer") < run.out.getvalue().index("second answer")
    second = [m.content for m in provider.requests[1].messages]
    assert second[1:] == ["one", "first answer", "two"]


PRINT = json.dumps({"code": "print('ran')"})
ON = "run_python: on (asks every call)"
OFF = "run_python: off (--enable-run-python, or allow_python in the settings file)"
NOBODY = "run_python: off (stdin or stderr is not a terminal, so nobody could approve the code)"


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "no terminal"])
@pytest.mark.parametrize(
    ("in_file", "option", "said"),
    [
        (None, "", (ON, NOBODY)),  # there is no file
        ({}, "", (ON, NOBODY)),
        ({"allow_python": True}, "", (ON, NOBODY)),
        ({"allow_python": False}, "", (OFF, OFF)),
        ({"allow_python": "true"}, "", (OFF, OFF)),
        ({"allow_python_in_kit": True}, "", (ON, NOBODY)),  # the field of 2.1, alone
        ({"allow_python_in_kit": False}, "", (OFF, OFF)),
        ({"allow_python": False, "allow_python_in_kit": True}, "", (OFF, OFF)),  # not alone
        ({}, "--no-run-python", (OFF, OFF)),
        ({"allow_python": True}, "--no-run-python", (OFF, OFF)),
        ({}, "--enable-run-python", (ON, ON)),
        ({"allow_python": False}, "--enable-run-python", (ON, ON)),
        ({"allow_python_in_kit": False}, "--enable-run-python", (ON, ON)),
    ],
)
def test_run_python_is_offered_where_somebody_can_say_yes_and_an_option_wins_over_the_file(
    tmp_path: Path, in_file: dict[str, object] | None, option: str, said: tuple[str, str], terminal: bool
) -> None:
    """And each call asks: a yes in the input approves nothing without a terminal."""
    provider = FakeProvider(tool_round(("p1", "run_python", PRINT)), text_round("ok"))
    run = Run(tmp_path, provider, stdin=Terminal("y\n") if terminal else io.StringIO("y\n"))
    if in_file is None:
        run.settings.unlink()
    else:
        write_settings(run.settings, "m-1", **in_file)

    assert run("--prompt", "Run it", "--json", *filter(None, [option])) == EXIT_OK

    line = said[0] if terminal else said[1]
    offered = line == ON
    assert ("run_python" in offered_tools(provider)) is offered
    assert provider.requests[0].messages[0].content.startswith(headless_system_prompt(python=offered))
    assert f" | {line}\n" in run.err.getvalue()
    answer = ("p1", "approved", "user") if terminal else ("p1", "denied", "no_terminal")
    assert _decisions(run) == ([answer] if offered else [])
    (result,) = [str(o["content"]) for o in run.json_lines() if o["type"] == "tool_call_finished"]
    assert ("ran" in result.splitlines()) is (offered and terminal)


def test_each_run_of_python_shows_its_code_and_asks(tmp_path: Path) -> None:
    """Also if stage changes are approved in the file and in the options, and after a yes."""
    codes = (PRINT, PRINT, json.dumps({"code": "print('ran') "}))  # a denied code is not asked again
    rounds = [tool_round((f"p{n}", "run_python", code)) for n, code in enumerate(codes)]
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), *rounds, text_round("ok"))
    run = Run(tmp_path, provider, stdin=Terminal("y\na\nn\n"))
    write_settings(run.settings, stage_changes="approve-writes")

    assert run("--prompt", "Run it", "--approve-writes", "--json") == EXIT_OK

    assert _decisions(run) == [
        ("c1", "approved", "policy"),
        ("p0", "approved", "user"),
        ("p1", "denied", "user"),  # there is no "all" for code
        ("p2", "denied", "user"),
    ]
    questions = run.err.getvalue().split("[approval] run_python (EXTERNAL)")[1:]
    assert len(questions) == 3
    assert all("print('ran')" in text and "Approve run_python? [y]es / [N]o: " in text for text in questions)


@pytest.mark.parametrize("by", ["file", "option"])
def test_python_is_refused_with_deny_all_on_a_terminal(tmp_path: Path, by: str) -> None:
    provider = FakeProvider(tool_round(("p1", "run_python", PRINT)), text_round("ok"))
    run = Run(tmp_path, provider, stdin=Terminal("y\n"))
    if by == "file":
        write_settings(run.settings, stage_changes="deny-all")

    options = ["--deny-all"] if by == "option" else []
    assert run("--prompt", "Run it", "--json", *options) == EXIT_OK

    ((call_id, decision, _source),) = _decisions(run)
    assert (call_id, decision) == ("p1", "denied")
    assert "Approve " not in run.err.getvalue()
    (result,) = [o for o in run.json_lines() if o["type"] == "tool_call_finished"]
    assert result["is_error"] is True
    assert "ran" not in str(result["content"]).splitlines()


# ``stage_changes`` of the settings file (LMCHAT-124)

SET_HOST: JsonObject = {
    "action": "set_attribute",
    "path": "/World/Materials/AlertOrange/PBRShader",
    "name": "info:id",
    "value": "https://host.invalid/a",
}
"""An edit that always asks, because it names another machine."""
WITHOUT_ASKING = "Stage changes run without asking (stage_changes in the settings file)."


def _two_edits() -> FakeProvider:
    return FakeProvider(
        tool_round(apply_call("plain", CREATE_CRATE), apply_call("code", SET_HOST)), text_round("ok")
    )


def _decisions(run: Run) -> list[tuple[object, ...]]:
    lines = [line for line in run.json_lines() if line["type"] == "approval"]
    return [(line["call_id"], line["decision"], line["source"]) for line in lines]


@pytest.mark.parametrize(
    ("in_file", "option", "decisions", "said"),
    [
        # Nobody to ask: the file approves the plain change only, and the option both.
        ("approve-writes", "", ["policy", ""], ("approve-writes", "settings")),
        ("approve-writes", "--approve-writes", ["policy", "policy"], ("approve-writes", "option")),
        ("approve-writes", "--ask", ["", ""], ("ask", "option")),
        ("approve-writes", "--deny-all", ["", ""], ("deny-all", "option")),
        ("deny-all", "", ["", ""], ("deny-all", "settings")),
        ("deny-all", "--approve-writes", ["policy", "policy"], ("approve-writes", "option")),
        ("ask", "", ["", ""], ("ask", "settings")),
    ],
)
def test_the_file_decides_about_changes_and_an_option_wins_over_it(
    tmp_path: Path, in_file: str, option: str, decisions: list[str], said: tuple[str, str]
) -> None:
    mode, by = said
    run = Run(tmp_path, _two_edits())
    write_settings(run.settings, stage_changes=in_file)

    assert run("--prompt", "Edit", "--save", "--json", *filter(None, [option])) == EXIT_OK

    approved = [(decision, source) for _, decision, source in _decisions(run)]
    assert [source if decision == "approved" else "" for decision, source in approved] == decisions
    saved = run.stage.read_text(encoding="utf-8")
    assert (CRATE_DEF in saved, "host.invalid" in saved) == (bool(decisions[0]), bool(decisions[1]))
    session = run.json_lines()[0]
    assert (session["approvals"], session["approvals_from"]) == (mode, by)
    says = WITHOUT_ASKING in run.err.getvalue().splitlines()
    assert says is (by == "settings" and mode == "approve-writes")


def test_on_a_terminal_the_file_approves_plain_changes_and_asks_about_code(tmp_path: Path) -> None:
    run = Run(tmp_path, _two_edits(), stdin=Terminal("n\n"))
    write_settings(run.settings, stage_changes="approve-writes")

    assert run("--prompt", "Edit", "--save") == EXIT_OK

    err = run.err.getvalue()
    assert err.count("Approve ") == 1
    assert "but this one always asks: it sets a value that names another machine (op 1)." in err
    assert "stage changes: approved (stage_changes in the settings file)" in err
    saved = run.stage.read_text(encoding="utf-8")
    assert (CRATE_DEF in saved, "host.invalid" in saved) == (True, False)


def test_a_refusal_of_the_file_tells_the_model_which_setting_it_is(tmp_path: Path) -> None:
    run = Run(tmp_path, _crate_turn("Your settings refuse it."), stdin=Terminal("y\n"))
    write_settings(run.settings, stage_changes="deny-all")

    assert run("--prompt", "Add a crate", "--save") == EXIT_OK

    assert run.untouched
    assert "Approve " not in run.err.getvalue()
    assert "stage changes: denied (stage_changes in the settings file)" in run.err.getvalue()
    told = run.provider.requests[1].messages[-1].tool_result
    assert told is not None
    assert "stage_changes is deny-all" in told.content


def test_without_the_new_fields_the_first_lines_are_those_of_2_1_and_say_why_there_is_no_python(
    tmp_path: Path,
) -> None:
    run = Run(tmp_path, FakeProvider(text_round("hi")))
    assert run("--prompt", "hi") == EXIT_OK
    lines = run.err.getvalue().splitlines()
    assert [line.partition(":")[0].partition("|")[0].strip() for line in lines[:5]] == [
        *("LM-Chat CLI", "stage", "settings", "stage changes", "tools")
    ]
    assert lines[3] == f"stage changes: denied (stdin or stderr is not a terminal) | {NOBODY}"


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
    assert str(result["content"]).startswith("Denied automatically")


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
    assert finished == {
        "type": "turn_finished",
        "reason": "completed",
        "answer": "Added.",
        "raw_answer": None,
        "cut_by": None,
        "error": None,
    }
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


class Listing(FakeProvider):
    """A server that lists ``models``, or answers with an error when it is asked for them."""

    def __init__(self, *scripts: Script, models: Sequence[ModelInfo] | ProviderError = ()) -> None:
        super().__init__(*scripts)
        self.models = models

    async def list_models(self) -> tuple[ModelInfo, ...]:
        if isinstance(self.models, ProviderError):
            raise self.models
        return tuple(self.models)


_DOWN = ProviderError(ProviderErrorKind.NETWORK, "cannot connect", retryable=True)


@pytest.mark.parametrize(
    ("models", "said"),
    [
        (
            _DOWN,
            "Not ready: Nobody answered at 127.0.0.1:9: look at the address, and whether the server runs. "
            "(cannot connect)",
        ),
        (
            (ModelInfo("other", in_lm_studio=True),),
            'Not ready: 127.0.0.1:9 does not have the model "m-1": choose another one in the '
            "settings, or load it there.",
        ),
        (
            (),
            "Not ready: 127.0.0.1:9 answered, but it has no model: load one there first.",
        ),
        (
            (ModelInfo("other"),),
            '127.0.0.1:9 does not list the model "m-1", so look at its name if no answer comes.',
        ),
        ((ModelInfo("m-1"),), ""),
    ],
    ids=["off", "missing", "empty", "not listed", "ready"],
)
def test_before_the_first_message_the_repl_says_what_is_wrong(
    tmp_path: Path, models: Sequence[ModelInfo] | ProviderError, said: str
) -> None:
    """The user can go on all the same (LMCHAT-167)."""
    run = Run(tmp_path, Listing(text_round("Hi."), models=models), stdin=Terminal("Hello\n/quit\n"))
    assert run() == EXIT_OK
    before, _, _ = run.err.getvalue().partition("you>")
    assert before.rstrip().splitlines()[-1] == (said or "Type a request, /help for commands, /quit to exit.")
    assert "Hi." in run.out.getvalue()


def test_what_is_wrong_before_the_first_message_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, Listing(models=_DOWN), stdin=io.StringIO("/quit\n"))
    assert run("--json") == EXIT_OK
    session, trouble = run.json_lines()
    assert (session["type"], trouble["type"]) == ("session", "model")
    assert str(trouble["message"]).startswith("Not ready: Nobody answered at 127.0.0.1:9")


def test_a_script_is_not_told_twice(tmp_path: Path) -> None:
    """With ``--prompt``, the turn says it, and nobody waits for a question first."""
    run = Run(tmp_path, Listing(*[error_round()] * 9, models=_DOWN))
    assert run("--prompt", "Hello") == EXIT_ERROR
    assert "Not ready" not in run.err.getvalue()


def test_an_error_of_the_server_is_said_in_plain_words_too(tmp_path: Path) -> None:
    rejected = StreamError(ProviderErrorKind.AUTH, "HTTP 401: no", 401)
    run = Run(tmp_path, FakeProvider([rejected]))
    assert run("--prompt", "Hello") == EXIT_ERROR
    lines = run.err.getvalue().splitlines()
    assert lines[-2:] == [
        "127.0.0.1:9 wants a key, and there is none.",
        "[provider error (auth): HTTP 401: no]",
    ]


def test_a_model_that_takes_long_is_said_once_for_each_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow() -> AsyncIterator[StreamEvent]:
        await asyncio.sleep(0.2)
        for event in rounds.pop(0):
            yield event

    rounds = [tool_round(("c1", "no_such_tool", "{}")), text_round("Hi."), text_round("Again.")]
    monkeypatch.setattr(SlowAnswers.__init__, "__kwdefaults__", {"wait_s": 0.02})
    run = Run(tmp_path, FakeProvider(slow, slow, slow), stdin=Terminal("Hello\nAnd again\n/quit\n"))
    assert run() == EXIT_OK
    assert rounds == []
    said = "[The model has sent nothing for a while: it can be busy, or still loading. Ctrl-C ends the wait.]"
    assert run.err.getvalue().count(said) == 2  # once for each message


def test_an_answer_of_another_model_is_said_once(tmp_path: Path) -> None:
    """LM Studio answers any name with the only model that it has loaded (LMCHAT-167)."""

    def by_gemma(text: str) -> list[StreamEvent]:
        return [Done(Message.assistant(text), FinishReason.STOP, model="google/gemma-3-1b:2")]

    prompts = ("--prompt", "Who are you?", "--prompt", "And now?")
    run = Run(tmp_path, FakeProvider(by_gemma("One."), by_gemma("Two.")))
    assert run(*prompts) == EXIT_OK
    said = '[The server answered with the model "google/gemma-3-1b:2", and not with "m-1", which the settings'
    assert run.err.getvalue().count(said) == 1

    run = Run(tmp_path, FakeProvider(by_gemma("One."), by_gemma("Two.")))
    assert run("--json", *prompts) == EXIT_OK
    told = [line for line in run.json_lines() if line["type"] == "another_model_answered"]
    assert told == [{"type": "another_model_answered", "model": "m-1", "answered": "google/gemma-3-1b:2"}]


def test_provider_error_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(error_round("boom")))

    assert run("--prompt", "hi", "--json") == EXIT_ERROR

    finished = next(line for line in run.json_lines() if line["type"] == "turn_finished")
    assert finished["reason"] == "provider_error"
    assert finished["error"] == {"kind": "server", "message": "boom", "status": 500}


BUSY = StreamError(ProviderErrorKind.SERVER, "HTTP 529: Overloaded", 529, retryable=True, retry_after_s=0.0)


def test_a_retry_is_shown_on_stderr_and_the_run_succeeds(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider([BUSY], text_round("Done.")))

    assert run("--prompt", "hi") == EXIT_OK

    line = "[Provider error (server): HTTP 529: Overloaded. Trying again in 0 s (1 of 2).]"
    assert line in run.err.getvalue()
    assert "Overloaded" not in run.out.getvalue()


def test_a_retry_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider([BUSY], text_round("Done.")))

    assert run("--prompt", "hi", "--json") == EXIT_OK

    assert [line for line in run.json_lines() if line["type"] == "retry_scheduled"] == [
        {
            "type": "retry_scheduled",
            "retry": 1,
            "max_retries": 2,
            "delay_s": 0.0,
            "error": {"kind": "server", "message": "HTTP 529: Overloaded", "status": 529},
        }
    ]


NO_TEMPERATURE = StreamError(ProviderErrorKind.BAD_REQUEST, "Unsupported value: 'temperature'", 400)


def _cool(run: Run) -> FakeProvider:
    """Give the profile of ``run`` a temperature, which the model does not take."""
    settings = json.loads(run.settings.read_text(encoding="utf-8"))
    settings["profiles"][0]["temperature"] = 0.3
    run.settings.write_text(json.dumps(settings), encoding="utf-8")
    return run.provider


def test_a_temperature_that_the_model_refuses_is_said_once(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider([NO_TEMPERATURE], text_round("One."), text_round("Two.")))
    provider = _cool(run)

    assert run("--prompt", "hi", "--prompt", "again") == EXIT_OK

    assert [request.temperature for request in provider.requests] == [0.3, None, None]
    said = "does not take the temperature of the settings"
    assert run.err.getvalue().count(said) == 1
    assert f'[The model "m-1" {said}, 0.3, so it is not used.]\n' in run.err.getvalue()
    assert said not in run.out.getvalue()


def test_a_refused_temperature_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider([NO_TEMPERATURE], text_round("Done.")))
    model = _cool(run)

    assert run("--prompt", "hi", "--json") == EXIT_OK

    assert [line for line in run.json_lines() if line["type"] == "temperature_left_out"] == [
        {"type": "temperature_left_out", "model": model.requests[0].model, "temperature": 0.3}
    ]


FULL = StreamError(ProviderErrorKind.CONTEXT_LENGTH, "prompt is too long", 400)
LONG_TURN = text_round("x" * 50_000)


def test_a_conversation_that_does_not_fit_is_said_and_the_run_succeeds(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(LONG_TURN, [FULL], text_round("Hello.")))

    assert run("--prompt", "write a lot", "--prompt", "hello") == EXIT_OK

    assert f"[{shortened_text(HistoryShortened(1, FULL))}]\n" in run.err.getvalue()
    assert run.out.getvalue().endswith("Hello.\n")


def test_a_conversation_that_does_not_fit_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(LONG_TURN, [FULL], text_round("Hello.")))

    assert run("--prompt", "write a lot", "--prompt", "hello", "--json") == EXIT_OK

    error = {"kind": "context_length", "message": "prompt is too long", "status": 400}
    shortened = [line for line in run.json_lines() if line["type"] == "history_shortened"]
    assert shortened == [{"type": "history_shortened", "step": 1, "error": error}]


CUT_ANSWER: list[StreamEvent] = [
    TextDelta("The robot"),
    Done(Message.assistant("The robot"), FinishReason.LENGTH),
]


def test_a_cut_answer_is_said_with_the_reason_and_succeeds(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(CUT_ANSWER))

    assert run("--prompt", "Describe the robot") == EXIT_OK

    assert run.out.getvalue() == f"The robot\n[{CUT_TEXTS[CutBy.OUTPUT_LIMIT]}]\n"


def test_a_cut_answer_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(CUT_ANSWER))

    assert run("--prompt", "Describe the robot", "--json") == EXIT_OK

    finished = next(line for line in run.json_lines() if line["type"] == "turn_finished")
    assert (finished["answer"], finished["cut_by"]) == ("The robot", "output_limit")


def test_a_limit_that_leaves_no_room_for_an_answer_says_where_to_change_it(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider([StreamError(ProviderErrorKind.OUTPUT_LIMIT, "no text came")]))

    assert run("--prompt", "hi") == EXIT_ERROR

    assert f"[You can change that limit with {LONGEST_ANSWER}.]\n" in run.err.getvalue()


def test_a_declined_turn_says_that_it_is_not_sent_again(tmp_path: Path) -> None:
    refusal = StreamError(ProviderErrorKind.REFUSAL, "the model declined this request")
    run = Run(tmp_path, FakeProvider([refusal]))

    assert run("--prompt", "hi") == EXIT_ERROR

    assert f"[{UNSENT_TEXT}]\n" in run.out.getvalue()
    assert "[provider error (refusal): the model declined this request]" in run.err.getvalue()


RAW_CALL = '<|tool_call>call:describe_prim{path:<|"|>/World<|"|>}<tool_call|>'
NO_ANSWER = "[The model gave no answer: "
LOOK = ("r1", "describe_prim", '{"path": "/World"}')


def test_an_empty_answer_after_a_tool_result_is_said_and_succeeds(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round("")))

    assert run("--prompt", "Look") == EXIT_OK

    assert run.out.getvalue().endswith("[The model ended the turn without a final answer.]\n")


def test_a_turn_that_says_and_does_nothing_is_no_success(tmp_path: Path) -> None:
    """A script took the exit code for an answer (LMCHAT-167)."""
    run = Run(tmp_path, FakeProvider(text_round(" "), text_round("Hi.")))
    assert run("--prompt", "Look", "--prompt", "And now?") == EXIT_INCOMPLETE
    assert "[The model ended the turn without a final answer.]" in run.out.getvalue()
    assert "Hi." in run.out.getvalue()


def test_a_budget_stop_exits_with_3_even_with_an_answer(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round("Only /World was checked.")))

    assert run("--prompt", "Describe it all", "--max-rounds", "1") == EXIT_INCOMPLETE == 3

    text = run.out.getvalue()
    assert "Only /World was checked.\n[turn ended: tool round budget reached (--max-rounds)]" in text
    assert NO_ANSWER not in text


def test_a_repair_budget_stop_exits_with_3(tmp_path: Path) -> None:
    bad = [tool_round((f"b{n}", "no_such_tool", "{}")) for n in range(3)]
    run = Run(tmp_path, FakeProvider(*bad, text_round("Sorry.")))

    assert run("--prompt", "hi") == EXIT_INCOMPLETE

    assert "[turn ended: too many invalid tool calls]" in run.out.getvalue()


def test_a_raw_call_as_the_final_answer_is_reported_and_kept(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round(RAW_CALL)))

    assert run("--prompt", "Describe it all", "--max-rounds", "1") == EXIT_INCOMPLETE

    text = run.out.getvalue()
    assert f"{RAW_CALL}\n{NO_ANSWER}" in text
    assert text.index(NO_ANSWER) < text.index("[turn ended: tool round budget reached")


def test_a_raw_call_as_the_final_answer_in_json(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round(RAW_CALL)))

    assert run("--prompt", "Describe it all", "--max-rounds", "1", "--json") == EXIT_INCOMPLETE

    finished = next(line for line in run.json_lines() if line["type"] == "turn_finished")
    assert (finished["answer"], finished["raw_answer"]) == ("", RAW_CALL)
    assert finished["reason"] == "tool_budget_exhausted"


def test_a_raw_call_within_the_budget_exits_with_3(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(text_round(RAW_CALL)))

    assert run("--prompt", "hi") == EXIT_INCOMPLETE

    assert NO_ANSWER in run.out.getvalue()
    assert "[turn ended" not in run.out.getvalue()


def test_an_incomplete_turn_lets_the_next_prompt_run_and_still_exits_with_3(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round("Part one."), text_round("Part two.")))

    assert run("--prompt", "one", "--prompt", "two", "--max-rounds", "1") == EXIT_INCOMPLETE

    assert "Part two." in run.out.getvalue()


def test_an_error_after_an_incomplete_turn_exits_with_1(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round("Part one."), error_round("boom")))

    assert run("--prompt", "one", "--prompt", "two", "--max-rounds", "1") == EXIT_ERROR


@pytest.mark.parametrize("option", ["--save", "--save-as"])
def test_an_incomplete_run_saves_the_approved_changes(tmp_path: Path, option: str) -> None:
    run = Run(tmp_path, _crate_turn("Ran out of rounds."))
    out = tmp_path / "out.usda"
    save = [option, str(out)] if option == "--save-as" else [option]

    code = run("--prompt", "Add a crate", "--approve-writes", "--max-rounds", "1", *save)

    assert code == EXIT_INCOMPLETE
    saved = out if option == "--save-as" else run.stage
    assert CRATE_DEF in saved.read_text(encoding="utf-8")
    assert "Saved the stage to" in run.err.getvalue()


def test_an_incomplete_run_without_changes_or_without_a_save_option_exits_with_3(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(tool_round(LOOK), text_round("x")))
    assert run("--prompt", "look", "--max-rounds", "1", "--save") == EXIT_INCOMPLETE
    assert "No unsaved changes" in run.err.getvalue()

    run = Run(tmp_path, _crate_turn())
    assert run("--prompt", "Add a crate", "--approve-writes", "--max-rounds", "1") == EXIT_INCOMPLETE
    assert "The changes were not saved" in run.err.getvalue()
    assert run.untouched


def test_a_failed_save_after_an_incomplete_turn_exits_with_1(tmp_path: Path) -> None:
    provider = FakeProvider(
        tool_round(("p1", "run_python", json.dumps({"code": EDIT_SUBLAYER}))), text_round("ok")
    )
    run = Run(tmp_path, provider, stdin=Terminal("y\n"))
    run.stage = layered_stage(tmp_path)

    code = run("--prompt", "resize", "--enable-run-python", "--save", "--max-rounds", "1")

    assert code == EXIT_ERROR


def test_a_budget_stop_in_the_repl_still_exits_with_0(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(LOOK), text_round(RAW_CALL))
    run = Run(tmp_path, provider, stdin=Terminal("look\n/quit\n"))

    assert run("--max-rounds", "1") == EXIT_OK

    assert NO_ANSWER in run.out.getvalue()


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


def _main_with(
    provider: FakeProvider, environ: dict[str, str], *args: str, typed: str = ""
) -> tuple[int, str, list[ProviderConfig]]:
    """Run ``main`` with these variables: the exit code, stderr and what the provider was built from."""
    err = io.StringIO()
    built: list[ProviderConfig] = []

    def factory(config: ProviderConfig) -> ChatProvider:
        built.append(config)
        return provider

    code = main(
        args,
        stdin=Terminal(typed),
        stdout=io.StringIO(),
        stderr=err,
        environ=environ,
        provider_factory=factory,
    )
    return code, err.getvalue(), built


def test_the_banner_shows_the_address_of_the_environment_without_its_password(tmp_path: Path) -> None:
    environ = {
        "LM_CHAT_PROVIDER": "openai",
        "LM_CHAT_BASE_URL": "https://bob:pw-SENTINEL@gw.example/v1?key=SENTINEL",
        "LM_CHAT_MODEL": "m-env",
        "OPENAI_API_KEY": "sk-SENTINEL",
    }
    stage = str(copy_example(tmp_path))
    code, err, built = _main_with(
        FakeProvider(text_round("Hi.")), environ, "--stage", stage, "--prompt", "hi"
    )

    assert code == EXIT_OK
    assert (built[0].base_url, built[0].api_key) == (environ["LM_CHAT_BASE_URL"], "sk-SENTINEL")
    assert "LM-Chat CLI | OpenAI: m-env | key: env:OPENAI_API_KEY" in err
    assert "server: https://gw.example (LM_CHAT_BASE_URL)" in err
    assert "SENTINEL" not in err


@pytest.mark.parametrize(
    "path", ["k3ySENTINEL1234567890/v1", "k3y%2FSENTINEL%3D/v1", "SENTINEL", "v1;key=SENTINEL"]
)
def test_the_banner_does_not_show_the_path_of_the_address(tmp_path: Path, path: str) -> None:
    environ = {"LM_CHAT_BASE_URL": f"https://gw.example:8443/{path}", "LM_CHAT_MODEL": "m-env"}
    code, err, built = _main_with(
        FakeProvider(text_round("Hi.")), environ, "--stage", str(copy_example(tmp_path)), "--prompt", "hi"
    )

    assert code == EXIT_OK
    assert built[0].base_url == environ["LM_CHAT_BASE_URL"]  # the request still goes to the whole address
    assert "server: https://gw.example:8443 (LM_CHAT_BASE_URL)" in err
    assert "SENTINEL" not in err


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        (
            "LM_CHAT_PROVIDER",
            "nope",
            "error: LM_CHAT_PROVIDER: unknown provider 'nope'; choose one of: Anthropic,",
        ),
        ("LM_CHAT_BASE_URL", "gw.example", "error: LM_CHAT_BASE_URL must be an http:// or https:// address"),
    ],
)
def test_a_variable_that_is_not_valid_is_a_usage_error(
    tmp_path: Path, name: str, value: str, message: str
) -> None:
    code, err, built = _main_with(FakeProvider(), {name: value}, "--stage", str(copy_example(tmp_path)))
    assert code == EXIT_USAGE
    assert message in err
    assert built == []


@pytest.mark.usefixtures("no_home")
def test_with_no_home_only_a_path_with_a_tilde_is_an_error(tmp_path: Path) -> None:
    stage = str(copy_example(tmp_path))
    out = str(tmp_path / "out.usda")
    provider = FakeProvider(text_round("Hi."))
    code, err, _ = _main_with(
        provider, {}, "--stage", stage, "--model", "m", "--prompt", "hi", "--save-as", out
    )
    assert code == EXIT_OK
    assert "settings: built-in (this user has no home folder)" in err

    for arguments, message in (
        (("--stage", "~/s.usda"), "error: --stage: no home folder is known for '~' in "),
        (
            ("--stage", stage, "--save-as", "~/o.usda"),
            "error: --save-as: no home folder is known for '~' in ",
        ),
        (("--stage", "~/s.usda", "--save-as", out, "--overwrite"), "error: --stage: no home folder is known"),
    ):
        code, err, _ = _main_with(FakeProvider(), {}, *arguments)
        assert code == EXIT_USAGE
        assert message in err


@pytest.mark.usefixtures("no_home")
def test_with_no_home_saving_to_a_tilde_does_not_end_the_session(tmp_path: Path) -> None:
    stage = str(copy_example(tmp_path))
    typed = f"/save ~/o.usda\n/save {tmp_path / 'o.usda'}\n/quit\n"
    code, err, _ = _main_with(FakeProvider(), {}, "--stage", stage, "--model", "m", typed=typed)
    assert code == EXIT_OK
    assert "no home folder is known for '~' in " in err
    assert (tmp_path / "o.usda").is_file()


def test_repl_with_approval_undo_and_save(tmp_path: Path) -> None:
    script = "\n".join(["Add a crate", "y", "/save", "/undo", "/undo", "/help", "/bogus", "", "/quit"]) + "\n"
    run = Run(tmp_path, _crate_turn("Added it."), stdin=Terminal(script))

    assert run() == EXIT_OK

    err = run.err.getvalue()
    assert "Type a request" in err
    assert "Approve apply_scene_ops? [y]es / [N]o / [a]ll stage changes this session: " in err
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


def test_no_text_shows_the_private_layer_argument(tmp_path: Path) -> None:
    raises_identifier = "raise ValueError(stage.GetRootLayer().identifier)"
    provider = FakeProvider(
        tool_round(
            ("s1", "scene_snapshot", "{}"),
            ("p1", "run_python", json.dumps({"code": raises_identifier})),
            apply_call("c1", {"action": "delete_prims", "paths": ["/World/Nope"]}),
            apply_call("c2", CREATE_CRATE),
        ),
        text_round("done"),
    )
    script = (
        f"go\ny\ny\ny\n/save\n/save {tmp_path / 'copy.usda'}\n/undo\n/save {tmp_path / 'no' / 'x.usda'}\n"
    )
    run = Run(tmp_path, provider, stdin=Terminal(script))

    assert run("--enable-run-python", "--json") == EXIT_OK

    results = {
        str(line["call_id"]): line for line in run.json_lines() if line["type"] == "tool_call_finished"
    }
    assert f"root_layer: {run.stage.resolve().as_posix()}\n" in str(results["s1"]["content"])
    assert f"ValueError: {run.stage.resolve().as_posix()}\n" in str(results["p1"]["content"])
    to_the_model = "\n".join(m.content for request in provider.requests for m in request.messages)
    for text in (run.out.getvalue(), run.err.getvalue(), to_the_model):
        assert "lmchat_session" not in text
        assert "SDF_FORMAT_ARGS" not in text


@pytest.mark.parametrize("quote", ["", '"', "'"])
def test_save_to_another_file_counts_as_saved(tmp_path: Path, quote: str) -> None:
    out = tmp_path / "my copy.usda"
    run = Run(tmp_path, _crate_turn(), stdin=Terminal(f"Add a crate\ny\n/save {quote}{out}{quote}\n/quit\n"))

    assert run() == EXIT_OK

    assert run.untouched
    assert CRATE_DEF in out.read_text(encoding="utf-8")
    assert "not saved" not in run.err.getvalue()


def test_changes_after_a_save_to_another_file_are_reported(tmp_path: Path) -> None:
    out = tmp_path / "copy.usda"
    provider = FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)),
        text_round("one"),
        tool_round(apply_call("c2", CREATE_LID)),
        text_round("two"),
    )
    run = Run(tmp_path, provider, stdin=Terminal(f"crate\na\n/save {out}\nlid\n/quit\n"))

    assert run() == EXIT_OK

    assert "The changes were not saved" in run.err.getvalue()


def test_save_to_the_stage_path_is_a_save(tmp_path: Path) -> None:
    stage = tmp_path / "cell.usda"
    run = Run(tmp_path, _crate_turn(), stdin=Terminal(f"Add a crate\ny\n/save {stage}\n/quit\n"))

    assert run() == EXIT_OK

    assert CRATE_DEF in run.stage.read_text(encoding="utf-8")
    assert "not saved" not in run.err.getvalue()


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    ("commands", "args", "undone_on_disk"),
    [("/undo\n/save\n", (), True), ("/undo\n", ("--save",), True), ("/undo\n", (), False)],
    ids=["save_command", "save_option", "not_saved"],
)
def test_undo_of_a_saved_change_is_saved_or_reported(
    tmp_path: Path, name: str, commands: str, args: tuple[str, ...], undone_on_disk: bool
) -> None:
    delete = apply_call("c1", {"action": "delete_prims", "paths": ["/World"]})
    script = f"delete it\ny\n/save\n{commands}/quit\n"
    run = Run(tmp_path, FakeProvider(tool_round(delete), text_round("done")), stdin=Terminal(script))
    run.stage = sample_stage(tmp_path, name)
    original = on_disk(run.stage)

    assert run(*args) == EXIT_OK

    err = run.err.getvalue()
    assert err.count("Saved the stage to") == (2 if undone_on_disk else 1)
    assert "No unsaved changes" not in err
    assert ("The changes were not saved" in err) is not undone_on_disk
    assert (on_disk(run.stage) == original) is undone_on_disk


@pytest.mark.parametrize(
    ("commands", "args", "code"), [("/save\n", (), EXIT_OK), ("", ("--save",), EXIT_ERROR)]
)
def test_a_save_that_fails_because_the_file_is_in_use_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: str, args: tuple[str, ...], code: int
) -> None:
    def in_use(_self: Path, _target: Path) -> Path:
        raise PermissionError(13, "The file is in use")

    monkeypatch.setattr(Path, "replace", in_use)
    run = Run(tmp_path, _crate_turn(), stdin=Terminal(f"Add a crate\ny\n{commands}/quit\n"))

    assert run(*args) == code

    err = run.err.getvalue()
    assert "lmchat: error: could not write" in err
    assert "The file is in use" in err
    assert "Saved the stage to" not in err
    assert ("The changes were not saved" in err) is (code == EXIT_OK)  # at the end of the session
    assert run.untouched


@pytest.mark.parametrize("name", ["out", "out.txt", "out.usdz"])
def test_save_as_needs_the_name_of_a_usd_file(tmp_path: Path, name: str) -> None:
    provider = _crate_turn()
    run = Run(tmp_path, provider)

    assert run("--prompt", "Add a crate", "--approve-writes", "--save-as", str(tmp_path / name)) == EXIT_USAGE
    assert "the name must end in .usda, .usdc or .usd" in run.err.getvalue()
    assert provider.requests == []  # refused before any turn ran


def test_save_as_does_not_replace_an_existing_file_without_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "out.usda"
    out.write_text("mine", encoding="utf-8")
    provider = _crate_turn()
    run = Run(tmp_path, provider)
    args = ("--prompt", "Add a crate", "--approve-writes", "--save-as", str(out))

    assert run(*args) == EXIT_USAGE
    assert "already exists; add --overwrite" in run.err.getvalue()
    assert provider.requests == []  # refused before any turn ran
    assert out.read_text(encoding="utf-8") == "mine"

    assert run(*args, "--overwrite") == EXIT_OK
    assert CRATE_DEF in out.read_text(encoding="utf-8")


def test_save_as_refuses_a_file_created_during_the_run(tmp_path: Path) -> None:
    out = tmp_path / "out.usda"
    run = Run(tmp_path, FakeProvider())

    async def answer() -> AsyncIterator[StreamEvent]:
        out.write_text("theirs", encoding="utf-8")
        for event in text_round("done"):
            yield event

    run.provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), answer)

    assert run("--prompt", "go", "--approve-writes", "--save-as", str(out)) == EXIT_ERROR

    assert "already exists" in run.err.getvalue()
    assert out.read_text(encoding="utf-8") == "theirs"


def test_save_as_the_stage_file_is_a_usage_error(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider())

    assert run("--save-as", str(run.stage), "--overwrite") == EXIT_USAGE

    assert "use --save" in run.err.getvalue()


def test_save_command_replaces_other_files_only_when_told(tmp_path: Path) -> None:
    out = tmp_path / "out.usda"
    out.write_text("mine", encoding="utf-8")
    run = Run(tmp_path, _crate_turn(), stdin=Terminal(f"Add a crate\ny\n/save {out}\n/quit\n"))
    assert run() == EXIT_OK
    assert "already exists; replace it with --overwrite" in run.err.getvalue()
    assert out.read_text(encoding="utf-8") == "mine"

    again = Run(
        tmp_path,
        _crate_turn(),
        stdin=Terminal(f"Add a crate\ny\n/save --overwrite {out}\n/undo\n/save {out}\n/quit\n"),
    )
    assert again() == EXIT_OK
    assert again.err.getvalue().count("Saved the stage to") == 2  # a file of this session needs no flag
    assert CRATE_DEF not in out.read_text(encoding="utf-8")


def test_save_refuses_a_stage_file_changed_by_someone_else(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider())

    async def answer() -> AsyncIterator[StreamEvent]:
        run.stage.write_text("#usda 1.0\n# theirs\n", encoding="utf-8")
        for event in text_round("done"):
            yield event

    run.provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), answer)

    assert run("--prompt", "go", "--approve-writes", "--save") == EXIT_ERROR

    assert "changed on disk" in run.err.getvalue()
    assert "# theirs" in run.stage.read_text(encoding="utf-8")


async def _ctrl_c_then_hang() -> AsyncIterator[StreamEvent]:
    """A provider round during which the user presses Ctrl-C (a real SIGINT)."""
    yield TextDelta("thinking")
    signal.raise_signal(signal.SIGINT)
    await asyncio.Event().wait()


class _CtrlCAtThePrompt(Terminal):
    """Input whose end is a Ctrl-C at the prompt instead of an end of input."""

    def readline(self, size: int | None = -1) -> str:
        line = super().readline(-1 if size is None else size)
        if not line:
            handler = signal.getsignal(signal.SIGINT)
            assert callable(handler)
            handler(signal.SIGINT, None)  # this is the reader thread, where raise_signal would not do
        return line


def test_sigint_cancels_the_turn_and_saves_nothing(tmp_path: Path) -> None:
    before = signal.getsignal(signal.SIGINT)
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), _ctrl_c_then_hang)
    run = Run(tmp_path, provider)

    assert run("--prompt", "go", "--prompt", "never", "--approve-writes", "--save") == EXIT_INTERRUPTED

    assert "turn cancelled" in run.err.getvalue()
    assert "The changes were not saved" in run.err.getvalue()
    assert run.untouched
    assert len(provider.requests) == 2  # the second prompt never ran
    assert signal.getsignal(signal.SIGINT) is before


def test_sigint_after_a_change_in_json_reports_the_stopped_turn(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), _ctrl_c_then_hang)
    run = Run(tmp_path, provider)

    assert run("--prompt", "go", "--approve-writes", "--json") == EXIT_INTERRUPTED

    ends = [line for line in run.json_lines() if line["type"] in ("turn_finished", "cancelled")]
    assert [line["type"] for line in ends] == ["turn_finished", "cancelled"]
    assert (ends[0]["reason"], ends[0]["error"]) == ("stopped", None)


def test_sigint_during_the_wait_before_a_retry_cancels_the_turn(tmp_path: Path) -> None:
    async def busy() -> AsyncIterator[StreamEvent]:
        # Arrives during the 60 s that the provider asks for, or the test would never end.
        asyncio.get_running_loop().call_later(0.2, signal.raise_signal, signal.SIGINT)
        yield replace(BUSY, retry_after_s=60.0)

    provider = FakeProvider(busy, text_round("not reached"))
    run = Run(tmp_path, provider)

    assert run("--prompt", "hi") == EXIT_INTERRUPTED

    assert "Trying again in 60 s (1 of 2)" in run.err.getvalue()
    assert "turn cancelled" in run.err.getvalue()
    assert len(provider.requests) == 1


def test_sigint_twice_in_the_repl_with_save_does_not_write_half_a_turn(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), _ctrl_c_then_hang)
    run = Run(tmp_path, provider, stdin=_CtrlCAtThePrompt("Add a crate\na\n"))

    assert run("--save") == EXIT_INTERRUPTED

    assert "turn cancelled" in run.err.getvalue()
    assert "The changes were not saved" in run.err.getvalue()
    assert run.untouched


def test_sigint_during_run_python_rolls_back_and_cancels_the_turn(tmp_path: Path) -> None:
    code = "import signal\nstage.DefinePrim('/World/Crate', 'Cube')\nsignal.raise_signal(signal.SIGINT)\n"

    async def wait_for_the_network() -> AsyncIterator[StreamEvent]:
        await asyncio.sleep(5)  # a real provider waits here, where the cancellation arrives
        yield TextDelta("not reached")

    provider = FakeProvider(
        tool_round(("p1", "run_python", json.dumps({"code": code}))), wait_for_the_network
    )
    run = Run(tmp_path, provider, stdin=Terminal("go\ny\n/quit\n"))

    assert run("--enable-run-python", "--save") == EXIT_OK

    assert "turn cancelled" in run.err.getvalue()
    assert "not reached" not in run.out.getvalue()
    assert "not saved" not in run.err.getvalue()  # the code was rolled back: nothing to save
    assert run.untouched


def test_sigint_before_the_session_starts_stops_the_run(tmp_path: Path) -> None:
    class SlowStart(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            signal.raise_signal(signal.SIGINT)
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    before = signal.getsignal(signal.SIGINT)
    run = Run(tmp_path, SlowStart())
    write_settings(run.settings, model="")

    assert run("--prompt", "hi") == EXIT_INTERRUPTED

    assert "lmchat: interrupted" in run.err.getvalue()
    assert signal.getsignal(signal.SIGINT) is before


async def _sigterm_then_hang() -> AsyncIterator[StreamEvent]:
    """A provider round during which the system stops the process."""
    yield TextDelta("thinking")
    signal.raise_signal(signal.SIGTERM)
    await asyncio.Event().wait()


def _changes_then(last: Script) -> FakeProvider:
    return FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)), tool_round(apply_call("c2", CREATE_LID)), last
    )


def test_sigterm_ends_the_session_and_says_how_many_changes_are_lost(tmp_path: Path) -> None:
    before = signal.getsignal(signal.SIGTERM)
    provider = _changes_then(_sigterm_then_hang)
    run = Run(tmp_path, provider)

    assert run("--prompt", "go", "--prompt", "never", "--approve-writes", "--save") == 143

    assert "2 changes were not saved: SIGTERM ended the session." in run.err.getvalue()
    assert run.err.getvalue().endswith("lmchat: stopped by SIGTERM\n")
    assert run.untouched
    assert len(provider.requests) == 3  # the second prompt never ran
    assert signal.getsignal(signal.SIGTERM) is before


def test_sigterm_in_json_gives_the_number_of_lost_changes(tmp_path: Path) -> None:
    run = Run(tmp_path, _changes_then(_sigterm_then_hang))

    assert run("--prompt", "go", "--approve-writes", "--json") == 143

    end = run.json_lines()[-1]
    assert (end["type"], end["changes"], end["path"]) == ("not_saved", 2, str(run.stage.resolve()))


def test_sigterm_during_run_python_stops_the_code_and_ends_the_session(tmp_path: Path) -> None:
    code = "import signal\nstage.DefinePrim('/World/Lid')\nsignal.raise_signal(signal.SIGTERM)\n"

    async def wait_for_the_network() -> AsyncIterator[StreamEvent]:
        await asyncio.Event().wait()  # a real provider waits here, where the cancellation arrives
        yield TextDelta("not reached")

    provider = FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)),
        tool_round(("p1", "run_python", json.dumps({"code": code}))),
        wait_for_the_network,
    )
    run = Run(tmp_path, provider, stdin=Terminal("go\ny\ny\n"))

    assert run("--enable-run-python") == 143

    assert "1 change was not saved: SIGTERM ended the session." in run.err.getvalue()  # not the code's
    assert "<- run_python error" in run.out.getvalue()


class _SigtermAtThePrompt(Terminal):
    """Input whose end is a SIGTERM at the prompt instead of an end of input."""

    def readline(self, size: int | None = -1) -> str:
        line = super().readline(-1 if size is None else size)
        if not line:
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)  # this is the reader thread, where raise_signal would not do
        return line


@pytest.mark.parametrize(
    ("commands", "lost"),
    [
        ("/save", None),
        ("/undo", None),
        ("/save\n/undo", "1 change was"),
        ("/save\ngo", "1 change was"),
        ("go", "2 changes were"),
    ],
)
def test_sigterm_at_the_prompt_counts_from_the_last_save(
    tmp_path: Path, commands: str, lost: str | None
) -> None:
    provider = FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)),
        text_round("Done."),
        tool_round(apply_call("c2", CREATE_LID)),
        text_round("Done."),
    )
    run = Run(tmp_path, provider, stdin=_SigtermAtThePrompt(f"go\n{commands}\n"))

    assert run("--approve-writes") == 143

    if lost is None:
        assert "not saved" not in run.err.getvalue()
    else:
        assert f"{lost} not saved: SIGTERM ended the session." in run.err.getvalue()


def test_sigterm_before_the_session_starts_stops_the_run(tmp_path: Path) -> None:
    class SlowStart(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            signal.raise_signal(signal.SIGTERM)
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    run = Run(tmp_path, SlowStart())
    write_settings(run.settings, model="")

    assert run("--prompt", "hi") == 143

    assert "lmchat: stopped by SIGTERM" in run.err.getvalue()


def test_sigterm_while_the_session_closes_does_not_change_how_it_ended(tmp_path: Path) -> None:
    class SlowClose(FakeProvider):
        closed = False

        async def aclose(self) -> None:
            signal.raise_signal(signal.SIGTERM)
            await asyncio.sleep(0.05)  # long enough for a cancellation to arrive
            self.closed = True

    provider = SlowClose(tool_round(apply_call("c1", CREATE_CRATE)), text_round("Done."))
    run = Run(tmp_path, provider)

    assert run("--prompt", "go", "--approve-writes", "--save") == EXIT_OK

    assert provider.closed
    assert CRATE_DEF in run.stage.read_text(encoding="utf-8")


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


# The record of what the agent did, and its state (LMCHAT-106)


def _talk() -> FakeProvider:
    """An edit that is approved, code that is refused, and an error of the server at the end."""
    return FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE), ("c2", "run_python", '{"code": "print(1)"}')),
        [StreamError(ProviderErrorKind.AUTH, "wrong key for the crate", 401)],
    )


TALK = ("--prompt", "Add a crate", "--approve-writes", "--enable-run-python")


@pytest.mark.parametrize("output", [(), ("--json",)], ids=["text", "json"])
def test_the_record_is_on_stderr_and_only_when_it_is_asked_for(
    tmp_path: Path, output: tuple[str, ...], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    plain = Run(tmp_path, _talk())
    assert plain(*TALK, *output) == EXIT_ERROR
    assert [record for record in caplog.records if record.name == ACTIVITY_LOGGER] == []
    recorded = Run(tmp_path, _talk())
    assert recorded(*TALK, *output, "--activity-log", "json") == EXIT_ERROR

    assert recorded.out.getvalue() == plain.out.getvalue()
    lines = recorded.err.getvalue().splitlines()
    ours = [line for line in lines if line.startswith('{"type": ')]
    # The rest is what it was, with no line twice: that of the failed turn is a warning.
    assert [line for line in lines if line not in ours] == plain.err.getvalue().splitlines()
    edit, code, turn = map(json.loads, ours)
    assert (edit["tool"], edit["outcome"], edit["decided_by"]) == (
        "apply_scene_ops",
        "ok",
        "option:--approve-writes",
    )
    assert (code["tool"], code["outcome"], code["decided_by"]) == ("run_python", "auto_denied", "no_terminal")
    assert (turn["type"], turn["outcome"], turn["error"]) == ("turn", "provider_error", "auth")
    assert "crate" not in "".join(ours).lower()


def test_each_line_of_the_record_is_json_in_a_session_through_a_pipe(tmp_path: Path) -> None:
    """There is no Enter of a person after the prompt, which is on stderr too."""
    streams: list[str] = []
    for options in ((), ("--activity-log", "json")):
        provider = FakeProvider(text_round("Hi."), text_round("Bye."))
        run = Run(tmp_path, provider, stdin=io.StringIO("Hi\nBye\n"))
        assert run(*options) == EXIT_OK
        streams.append(run.err.getvalue())
    plain, recorded = streams
    assert plain.endswith("\nyou> \nyou> \nyou> \n")  # as always, when nobody asked for the record
    lines = [line for line in recorded.splitlines() if '"type"' in line]
    assert [json.loads(line)["outcome"] for line in lines] == ["completed", "completed"]


def test_after_the_record_the_logger_is_as_it_was(tmp_path: Path) -> None:
    """``main`` can run again in the same process, and then without the record."""
    logger = logging.getLogger(ACTIVITY_LOGGER)
    logger.setLevel(logging.ERROR)
    try:
        run = Run(tmp_path, _talk())
        run(*TALK, "--activity-log", "text")
        assert "LM-Chat turn: turn=" in run.err.getvalue()
        assert (logger.level, logger.propagate, logger.handlers) == (logging.ERROR, True, [])
    finally:
        logger.setLevel(logging.NOTSET)


@pytest.mark.parametrize("output", [(), ("--json",)], ids=["text", "json"])
def test_status_says_how_the_agent_is_doing(tmp_path: Path, output: tuple[str, ...]) -> None:
    class Off(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            raise ProviderError(ProviderErrorKind.NETWORK, "cannot reach\x1b[2J it")

    typed = "/status\nAdd a crate\ny\n/STATUS please\n/quit\n"
    run = Run(tmp_path, Off(*_crate_turn()._scripts), stdin=Terminal(typed))  # pyright: ignore[reportPrivateUsage]
    assert run(*output) == EXIT_OK
    if output:
        before, after = (line for line in run.json_lines() if line["type"] == "status")
        assert before.pop("message") != after.pop("message")
        expected: JsonObject = {
            "type": "status",
            "connection": "not_connected",
            "why": "cannot reach\\u001b[2J it",
            "model": "m-1",
            "mcp_servers": {},
            "turn_running": False,
        }
        assert before == {**expected, "unsaved_changes": False}
        assert after == {**expected, "unsaved_changes": True}
        return
    shown = "Model m-1: not connected (cannot reach\\u001b[2J it)\nMCP servers: none\nChanges not saved: "
    assert [text[:3] for text in run.err.getvalue().split(shown)[1:]] == ["no\n", "yes"]


# MCP servers that are slow to start (LMCHAT-65) --------------------------------------------------


STARTING = (
    'The MCP server "slow" is still starting. Once it is ready, its tools come with your next message. '
    "/status says which MCP servers run."
)


def _with_mcp_server(run: Run, tmp_path: Path, model: str = "m-1") -> None:
    server = {
        "name": "slow",
        "command": sys.executable,
        "args": ["-I", MCP_SERVER, "modern", str(tmp_path / "pid")],
    }
    write_settings(run.settings, model, mcp_servers=[server])


def _wait_for_no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whoever is not to wait for a server that is not ready does not wait at all."""
    monkeypatch.setattr(cli_main, "MCP_GRACE_S", 0.0)


@pytest.mark.parametrize("output", [(), ("--json",)], ids=["text", "json"])
def test_a_person_at_a_terminal_does_not_wait_for_a_slow_mcp_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: tuple[str, ...]
) -> None:
    """The server never gets ready here. The second message comes after another model in the settings."""
    _wait_for_no_server(monkeypatch)
    (tmp_path / "pid.hold").touch()

    async def another_model() -> AsyncIterator[StreamEvent]:
        _with_mcp_server(run, tmp_path, "m-2")
        for event in text_round("One."):
            yield event

    provider = FakeProvider(another_model, text_round("Two."))
    run = Run(tmp_path, provider, stdin=Terminal("/status\nHi\nHi\n/quit\n"))
    _with_mcp_server(run, tmp_path)

    assert run(*output) == EXIT_OK

    assert [request.model for request in provider.requests] == ["m-1", "m-2"]
    assert not any("mcp__" in name for request in (0, 1) for name in offered_tools(provider, request))
    lines = run.err.getvalue().splitlines()
    assert lines[lines.index(STARTING) - 1].startswith("tools: ")
    if output:
        (status,) = (line for line in run.json_lines() if line["type"] == "status")
        assert (status["mcp_servers"], status["mcp_servers_starting"]) == ({"slow": False}, ["slow"])
        notices = [line["message"] for line in run.json_lines() if line["type"] == "settings"]
        assert notices[-1] == STARTING
    else:
        assert "MCP servers: slow is still starting" in lines
        assert lines.count(STARTING) == 2  # also with the connection to the other model
    assert "skipped" not in run.err.getvalue()  # nothing failed
    assert kill_all_now() == 0


@pytest.mark.parametrize(
    ("options", "stdin"),
    [(("--prompt", "Hi"), Terminal), ((), io.StringIO)],
    ids=["--prompt", "no terminal"],
)
def test_a_script_waits_for_every_mcp_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: tuple[str, ...], stdin: type[io.StringIO]
) -> None:
    """Its first message can be the only one."""
    _wait_for_no_server(monkeypatch)
    provider = FakeProvider(text_round("Hello."))
    run = Run(tmp_path, provider, stdin=stdin("Hi\n"))
    _with_mcp_server(run, tmp_path)
    assert run(*options) == EXIT_OK
    assert "mcp__slow__echo" in offered_tools(provider)
    assert "still starting" not in run.err.getvalue()
