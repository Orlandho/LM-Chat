# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The tab Model of the settings panel: providers, their keys, "Test" and "Find models" (LMCHAT-128, 130).

The servers of the models are real ones on this computer. Keys are placeholders, never real credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio

from orlandodorival.lm_chat.agent.events import CUT_TEXTS
from orlandodorival.lm_chat.app.environment import BASE_URL_VARIABLE, PROVIDER_VARIABLE, load_settings
from orlandodorival.lm_chat.app.panel_state import Kind, Tab, Tone
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import KeySource, SettingsStore, default_settings
from orlandodorival.lm_chat.domain import CutBy, JsonObject

from ..live_server.support import until
from ..providers.fake_server import FakeServer, Script
from .panel_support import Panel

SAVED = "Saved for the window, the command line and MCP."
KEY, OTHER_KEY, VARIABLE_KEY, FILE_KEY = (f"placeholder-{name}-0001" for name in ("a", "b", "env", "file"))
MODELS = json.dumps({"data": [{"id": "qwen"}, {"id": "gemma:latest"}]})
OPENAI = "https://api.openai.com"
A: JsonObject = {"name": "A", "base_url": "http://a:1/v1"}
B: JsonObject = {"name": "B", "base_url": "http://b:1/v1"}
TWO: JsonObject = {"active_profile": "A", "profiles": [A, B]}


@pytest_asyncio.fixture
async def server() -> AsyncGenerator[FakeServer]:
    fake = FakeServer()
    await fake.start()
    fake.script("GET", "/v1/models", Script(body=MODELS))
    yield fake
    await fake.stop()


def _at(server: FakeServer) -> JsonObject:
    """Settings with two profiles at ``server``."""
    local: JsonObject = {"name": "Local", "base_url": server.base_url}
    return {"active_profile": "Local", "profiles": [local, {**local, "name": "B"}]}


async def _checked(panel: Panel) -> str:
    """The result of the check that runs."""
    task = panel.controller.check_task
    assert task is not None
    await asyncio.wait_for(task, 30)
    assert panel.controller.check_task is None
    return panel.row("check").help


# ------------------------------------------------------------------ the limits of an answer


def test_the_text_about_a_cut_answer_names_the_row_that_changes_it(tmp_path: Path) -> None:
    label = Panel(tmp_path).row("profile.max_output_tokens").label.partition(",")[0]
    assert f'"{label}" on the tab Model' in CUT_TEXTS[CutBy.OUTPUT_LIMIT]


def test_the_row_says_when_the_model_did_not_take_the_temperature(tmp_path: Path) -> None:
    refused = {("A", 0.3)}
    profile: JsonObject = {**A, "temperature": 0.3, "default_model": "m"}
    fields: JsonObject = {"active_profile": "A", "profiles": [profile, {**B, "temperature": 0.3}]}
    panel = Panel(tmp_path, fields, refuses_temperature=lambda name, value: (name, value) in refused)

    def note() -> str:
        return panel.row("profile.temperature").note

    said = "The model did not take it, so it is not used."
    assert note() == said
    for key, value in (("temperature", "0.5"), ("default_model", "other"), ("base_url", "http://c:1/v1")):
        panel.set(f"profile.{key}", value)
        assert note() == ""  # nobody knows it yet
        panel.press("discard")
        assert note() == said
    panel.set("profile.temperature", "")
    assert note() == ""  # none is sent
    panel.press("discard")
    panel.set("profile.name", "Another name")
    assert note() == said
    panel.press("discard")
    panel.set("provider", "B")
    assert note() == ""
    refused.clear()
    panel.set("provider", "A")
    assert note() == ""


# ------------------------------------------------------------------ the list of providers


def test_the_provider_that_is_chosen_is_the_one_in_use_after_apply(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    names = [option.value for option in panel.row("provider").options]
    assert names == [profile.name for profile in default_settings().profiles]
    panel.set("provider", "OpenAI")
    assert panel.row("profile.base_url").value == f"{OPENAI}/v1"
    assert panel.apply() == SAVED
    assert panel.saved == {"schema_version": 2, "active_profile": "OpenAI"}
    assert panel.clicked == [{("active_profile",)}]


def test_add_a_provider_from_a_ready_address(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    ready: dict[str, str | bool] = {}
    panel.press("provider.add")
    panel.press("provider.add")  # away again
    assert "provider.new" not in panel.rows
    panel.press("provider.add")
    for option in panel.row("provider.new").options[1:]:
        panel.set("provider.new", option.value)
        assert "provider.new" not in panel.rows
        ready[option.value] = panel.row("profile.base_url").value
        number = "" if option.value == "My server" else " 2"
        assert panel.row("provider").value == f"{option.value}{number}"
        panel.press("discard")
        panel.press("provider.add")
    assert {
        "LM Studio": "http://localhost:1234/v1",
        "Ollama": "http://localhost:11434/v1",
        "OpenAI": f"{OPENAI}/v1",
        "Anthropic": "https://api.anthropic.com/v1",
        "Gemini": "https://generativelanguage.googleapis.com/v1beta",
        "NVIDIA": "https://integrate.api.nvidia.com/v1",
        "My server": "http://localhost:8000/v1",
    }.items() <= ready.items()

    panel.set("provider.new", "My server")
    panel.set("profile.name", "GPU box")
    panel.set("profile.base_url", "http://gpu:8000/v1")
    assert panel.apply() == SAVED
    profile = panel.settings.profile()
    assert (profile.name, profile.config.base_url) == ("GPU box", "http://gpu:8000/v1")
    assert len(panel.settings.profiles) == len(default_settings().profiles) + 1


def test_a_new_provider_takes_the_variable_of_a_service_only_there(tmp_path: Path) -> None:
    panel = Panel(tmp_path, environ={"OPENAI_API_KEY": VARIABLE_KEY})
    panel.press("provider.add")
    panel.set("provider.new", "OpenAI")
    assert "From the variable OPENAI_API_KEY. It goes to https://api.openai.com." in panel.row("key").help
    panel.set("profile.base_url", "https://gw.example/v1")
    assert panel.row("profile.api_key_env").value == ""
    assert panel.row("key").help.startswith("No key.")
    panel.set("profile.base_url", f"{OPENAI}/v1")
    assert panel.row("profile.api_key_env").value == "OPENAI_API_KEY"
    panel.set("profile.base_url", "https://gw.example/v1")
    panel.set("profile.api_key_env", "OPENAI_API_KEY")  # the user says so
    assert "It goes to https://gw.example." in panel.row("key").help
    panel.apply()
    assert panel.settings.profile().api_key_env == ("OPENAI_API_KEY",)


def test_a_new_provider_can_do_without_the_variable_of_its_service(tmp_path: Path) -> None:
    panel = Panel(tmp_path, environ={"OPENAI_API_KEY": VARIABLE_KEY})
    panel.press("provider.add")
    panel.set("provider.new", "OpenAI")
    panel.set("profile.api_key_env", "")
    assert panel.row("key").help.startswith("No key yet.")
    panel.set("profile.default_model", "m")
    panel.set("profile.api_key_env", "OPENAI_API_KEY")
    panel.set("profile.base_url", "https://gw.example/v1")  # what was typed for OpenAI goes with it
    assert panel.row("profile.api_key_env").value == ""
    assert panel.apply() == SAVED
    assert panel.settings.profile().api_key_env == ()


@pytest.mark.parametrize("own_list", [False, True])
def test_another_server_for_a_cloud_service_is_a_new_provider(tmp_path: Path, own_list: bool) -> None:
    openai: JsonObject = {
        "name": "OpenAI",
        "base_url": f"{OPENAI}/v1",
        "api_key_env": ["OPENAI_API_KEY"],
        "api_key": FILE_KEY,
    }
    fields: JsonObject = {"active_profile": "OpenAI"}
    fields |= {"profiles": [openai]} if own_list else {"profile_changes": {"OpenAI": {"api_key": FILE_KEY}}}
    panel = Panel(tmp_path, fields, environ={"OPENAI_API_KEY": VARIABLE_KEY})
    before = panel.settings.profile()
    panel.set("profile.default_model", "m")
    panel.set("profile.base_url", "https://gw.example:8443/v1")
    name = "OpenAI (gw.example:8443)"
    assert f'a new provider, "{name}".' in panel.row("profile.base_url").note
    assert panel.row("key").help.startswith("No key.")  # none of OpenAI goes there

    assert panel.apply() == SAVED
    settings = panel.settings
    new = settings.profile()
    assert (new.name, new.default_model, new.config.base_url) == (name, "m", "https://gw.example:8443/v1")
    assert (new.config.api_key, new.api_key_env) == ("", ())
    assert settings.profile("OpenAI") == before
    assert panel.row("provider").value == name
    panel.set("profile.base_url", "https://gw2.example/v1")  # it is the user's own now, and changes in place
    panel.apply()
    assert panel.settings.profile().name == name
    if not own_list:
        changes = panel.saved["profile_changes"]
        assert isinstance(changes, dict)
        assert changes["OpenAI"] == {"api_key": FILE_KEY}  # a version before 2.2 loses nothing


def test_a_local_or_the_same_server_changes_in_place(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    panel.set("profile.base_url", "http://192.0.2.7:1234/v1")
    assert panel.row("profile.base_url").note == ""
    panel.set("provider", "OpenAI")
    panel.set("profile.base_url", f"{OPENAI}/v2")
    assert panel.row("profile.base_url").note == ""
    assert panel.apply() == SAVED
    assert panel.saved["profile_changes"] == {
        "LM Studio": {"base_url": "http://192.0.2.7:1234/v1"},
        "OpenAI": {"base_url": f"{OPENAI}/v2"},
    }


def test_rename_a_provider_and_its_key_goes_along(tmp_path: Path) -> None:
    mine: JsonObject = {"name": "Mine", "base_url": "http://h:1/v1", "default_model": "m"}
    panel = Panel(tmp_path, {"profiles": [mine], "active_profile": "Mine"})
    panel.set("key", KEY)
    panel.press("key.save")
    for text in ("Min", "Mi", "Work"):
        panel.set("profile.name", text)
    assert panel.row("profile.name").saved == "Mine"
    assert "Saved for http://h:1" in panel.row("key").help
    panel.set("profile.default_model", "n")
    assert panel.apply() == SAVED
    profile = load_settings(panel.file, {}).profile()
    assert (profile.name, profile.default_model, profile.resolved_config({}).api_key) == ("Work", "n", KEY)
    assert panel.keys == {"Work": {"key": KEY, "server": "http://h:1"}}


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("  ", "It needs a name."),
        ("ollama", "It is too close to 'Ollama'"),
        ("Claude", "It is too close to 'Anthropic'"),
    ],
)
def test_a_name_that_cannot_be(tmp_path: Path, name: str, problem: str) -> None:
    panel = Panel(tmp_path)
    panel.set("profile.name", name)
    assert problem in panel.row("profile.name").problem
    assert panel.row("provider").value == "LM Studio"
    assert panel.apply().startswith(f"Nothing was saved. Name: {problem}")
    assert not panel.file.exists()


def test_remove_a_provider_and_its_key_but_not_the_one_in_use(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    assert "provider.remove" not in panel.enabled
    panel.set("provider", "Ollama")
    panel.set("key", KEY)
    panel.apply()
    assert "provider.remove" not in panel.enabled
    panel.set("provider", "LM Studio")
    panel.apply()
    panel.set("provider", "Ollama")
    panel.press("provider.remove")
    panel.press("cancel")
    assert panel.row("provider").value == "Ollama"
    panel.press("provider.remove")
    panel.press("confirm")
    assert panel.row("provider").value == "LM Studio"
    assert panel.keys  # until Apply
    assert panel.apply() == SAVED
    assert panel.saved["profile_changes"] == {"Ollama": None}
    assert not panel.keys

    panel.press("provider.add")
    panel.set("provider.new", "Ollama")  # and back
    panel.set("provider", "LM Studio")
    panel.apply()
    assert "profile_changes" not in panel.saved


def test_the_provider_that_a_variable_names_cannot_be_removed(tmp_path: Path) -> None:
    panel = Panel(tmp_path, TWO, environ={PROVIDER_VARIABLE: "b"})
    panel.set("provider", "B")
    assert "provider.remove" not in panel.enabled


def test_a_key_that_another_window_saved_goes_with_its_provider(tmp_path: Path) -> None:
    panel = Panel(tmp_path, TWO)
    panel.set("provider", "B")
    ProviderKeys(SettingsStore(panel.file)).save(panel.settings.profile("B"), KEY)
    panel.press("provider.remove")
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert not panel.keys


def test_a_file_with_its_own_profiles_next_to_the_changes_of_the_built_in_ones(tmp_path: Path) -> None:
    changes: JsonObject = {"Ollama": {"default_model": "o"}}
    profiles: list[JsonObject] = [{"name": "Mine", "base_url": "http://h/v1", "later": 1}]
    panel = Panel(tmp_path, json.loads(json.dumps({"profile_changes": changes, "profiles": profiles})))
    assert [option.value for option in panel.row("provider").options] == ["Mine"]
    assert "'profile_changes' is not used" in panel.row("provider").note
    panel.set("profile.default_model", "m")
    assert panel.apply() == SAVED
    assert panel.saved["profile_changes"] == changes
    assert panel.saved["profiles"] == [{**profiles[0], "default_model": "m"}]


def test_another_program_took_out_the_provider_on_the_screen(tmp_path: Path) -> None:
    profiles = [{"name": name, "base_url": "http://h/v1"} for name in ("A", "B")]
    panel = Panel(tmp_path, json.loads(json.dumps({"active_profile": "A", "profiles": profiles})))
    panel.set("provider", "B")
    panel.set("profile.default_model", "m")
    panel.write(json.loads(json.dumps({"active_profile": "A", "profiles": profiles[:1]})))
    assert "Nothing was saved: another program changed" in panel.apply()
    assert panel.row("provider").value == "A"
    assert [option.value for option in panel.row("provider").options] == ["A"]


def test_what_was_typed_for_a_provider_is_not_shown_for_another_one(tmp_path: Path) -> None:
    panel = Panel(tmp_path, TWO)
    panel.set("profile.default_model", "m")
    panel.set("profile.connect_timeout_s", "x")
    for name in ("AA", "A"):
        panel.set("profile.name", name)
    panel.controller.leave()
    panel.write({**TWO, "active_profile": "B"})
    panel.controller.open()
    values = [panel.row(f"profile.{name}").value for name in ("name", "default_model", "connect_timeout_s")]
    assert (panel.row("provider").value, values) == ("B", ["B", "", "10"])
    assert panel.apply() == SAVED  # what was typed for A, and was valid
    assert [profile.default_model for profile in panel.settings.profiles] == ["m", ""]


def test_a_new_name_for_a_provider_that_another_program_changed(tmp_path: Path) -> None:
    panel = Panel(tmp_path, TWO)
    panel.set("key", KEY)
    panel.press("key.save")
    panel.set("profile.name", "Work")
    panel.write({"active_profile": "A", "profiles": [{**A, "default_model": "theirs"}, B]})
    assert 'another program changed "A" meanwhile' in panel.apply()
    assert (panel.row("provider").value, panel.row("profile.name").saved) == ("Work", "")
    assert panel.row("key").help.startswith("No key.")  # it stays with A
    assert panel.apply() == SAVED
    assert {profile.name for profile in panel.settings.profiles} == {"A", "B", "Work"}
    assert panel.keys.keys() == {"A"}


# ------------------------------------------------------------------ keys


def test_save_replace_and_remove_a_key(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    panel = Panel(tmp_path, {"active_profile": "OpenAI"})
    row = panel.row("key")
    assert (row.kind, row.value, row.typed) == (Kind.SECRET, "", False)
    assert not {"key.save", "key.remove"} & panel.enabled
    for saves, key, label in ((1, KEY, "Save key"), (2, OTHER_KEY, "Replace key")):
        panel.set("key", f" {key} ")
        assert panel.row("key").buttons[0].label == label
        panel.press("key.save")
        assert panel.message == "The key is saved."
        assert panel.keys == {"OpenAI": {"key": key, "server": OPENAI}}
        assert (panel.row("key").typed, panel.view.values["key"]) == (False, "")
        assert "Saved for https://api.openai.com." in panel.row("key").help
        assert "apply" not in panel.enabled
        assert panel.saves == saves
    panel.press("key.remove")
    panel.press("cancel")
    assert panel.keys
    panel.press("key.remove")
    panel.press("confirm")
    assert (panel.message, panel.keys) == ("The key is removed.", {})
    assert panel.row("key").help.startswith("No key yet.")
    assert (panel.saves, panel.clicked) == (3, [])
    assert panel.saved == {"active_profile": "OpenAI"}
    told = f"{panel.everything_shown()}{caplog.text}{panel.view.states!r}{vars(panel.controller)!r}"
    assert KEY not in told
    assert OTHER_KEY not in told


def test_apply_saves_a_typed_key_after_the_address_that_it_is_for(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    panel.press("provider.add")
    panel.set("provider.new", "My server")
    panel.set("profile.base_url", "https://gw.example/v1")
    panel.set("key", KEY)
    assert "key.save" not in panel.enabled
    assert "Press Apply" in panel.row("key").note
    assert panel.apply() == SAVED
    assert panel.keys == {"My server": {"key": KEY, "server": "https://gw.example"}}
    assert not panel.row("key").typed
    assert panel.saves == 1


def test_a_key_that_is_only_typed_makes_apply_ready(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    panel.set("key", KEY)
    assert panel.apply() == SAVED
    assert panel.keys == {"LM Studio": {"key": KEY, "server": "http://localhost:1234"}}
    assert not panel.file.exists()


def test_a_typed_key_is_forgotten_with_its_provider_and_with_the_panel(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    panel.set("key", KEY)
    panel.set("provider", "OpenAI")
    assert not panel.row("key").typed
    panel.set("key", KEY)
    panel.controller.leave()
    panel.controller.open()
    assert not panel.row("key").typed
    panel.press("discard")
    assert "apply" not in panel.enabled


OTHER_SERVER: JsonObject = {**A, "base_url": "http://other:1/v1"}


@pytest.mark.parametrize("theirs", [{**TWO, "active_profile": "B"}, {**TWO, "profiles": [OTHER_SERVER, B]}])
@pytest.mark.parametrize("fails", [False, True])
def test_a_typed_key_is_only_for_the_provider_and_the_server_that_the_user_saw(
    tmp_path: Path, theirs: JsonObject, fails: bool
) -> None:
    """Another program puts another one in use, or changes the address, just before Apply."""
    panel = Panel(tmp_path, TWO)
    panel.set("profile.default_model", "m")
    panel.set("key", KEY)
    panel.write(theirs)
    if fails:
        panel.keys_file.write_text("{", encoding="utf-8")
    assert panel.apply().startswith(SAVED)
    assert not panel.row("key").typed  # nor does it wait for the other one
    if not fails:
        assert panel.keys == {"A": {"key": KEY, "server": "http://a:1"}}
        profile = load_settings(panel.file, {}).profile()
        assert profile.resolved_config({}).api_key == ""

    panel = Panel(tmp_path, TWO).go(Tab.LIMITS)
    panel.set("budgets.max_repairs", "5")
    panel.go(Tab.MODEL).set("key", KEY)
    panel.write({**theirs, "budgets": {"max_repairs": 6}})
    assert panel.apply().startswith("Nothing was saved")
    assert not panel.row("key").typed


def test_the_state_names_a_typed_key_on_every_tab_until_it_is_saved_or_dropped(tmp_path: Path) -> None:
    """The window keeps the text of a field while the state names it, and empties it at once after that."""
    panel = Panel(tmp_path)
    for way, key in enumerate(("one", "two", "three", "four")):
        assert panel.state.typed == ()
        panel.go(Tab.MODEL).set("key", f"placeholder-{key}")
        assert panel.state.typed == ("key",)
        assert panel.go(Tab.LIMITS).state.typed == ("key",)
        if way == 0:
            assert panel.apply() == SAVED
        elif way == 1:
            panel.press("discard")
        elif way == 2:
            panel.go(Tab.MODEL).set("provider", "Ollama")
        else:
            panel.controller.leave()
            panel.controller.open()
    assert panel.state.typed == ()


def test_a_key_stays_typed_while_a_question_takes_the_place_of_the_panel(tmp_path: Path) -> None:
    """It was not the user who left. No click counts meanwhile, and no second one waits after it."""
    panel = Panel(tmp_path)
    panel.set("key", KEY)
    panel.press("key.save")
    panel.set("key", OTHER_KEY)
    panel.press("key.remove")
    assert panel.question is not None
    states = len(panel.view.states)
    panel.controller.leave(typed_stays=True)
    assert len(panel.view.states) == states + 1  # one more, without the question and with the key
    assert (panel.question, panel.state.typed) == (None, ("key",))
    panel.press("key.save")
    assert OTHER_KEY not in str(panel.keys)  # no click counts meanwhile
    panel.controller.open()
    assert (panel.question, panel.state.typed) == (None, ("key",))
    panel.press("key.save")
    assert panel.keys == {"LM Studio": {"key": OTHER_KEY, "server": "http://localhost:1234"}}
    assert panel.state.typed == ()


@pytest.mark.parametrize("key", ["two\nlines", "\x07"])
def test_a_key_that_cannot_be_one_stays_typed(tmp_path: Path, key: str) -> None:
    panel = Panel(tmp_path)
    panel.set("key", key)
    panel.press("key.save")
    assert "it is empty, or has a line break or a hidden character" in panel.message
    assert panel.row("key").typed
    assert (panel.clicked, panel.saves) == ([], 0)
    panel.press("check.test")
    assert panel.message == "The key has a line break or a hidden character. Copy it again."
    assert panel.controller.check_task is None


def test_where_a_key_comes_from(tmp_path: Path) -> None:
    file: JsonObject = {"active_profile": "OpenAI", "profile_changes": {"OpenAI": {"api_key": FILE_KEY}}}
    panel = Panel(tmp_path, file, environ={"OPENAI_API_KEY": VARIABLE_KEY})
    text = panel.row("key").help
    assert text.startswith("From the variable OPENAI_API_KEY. It goes to https://api.openai.com.")
    assert "a saved key is not used" in text
    assert "key.remove" in panel.enabled  # the one of the file

    panel = Panel(tmp_path, file)
    assert panel.row("key").help.startswith("From the settings file. It goes to https://api.openai.com.")
    panel.set("key", KEY)
    panel.press("key.save")
    assert panel.saved == {"active_profile": "OpenAI"}
    assert load_settings(panel.file, {}).profile().key_status({}).source is KeySource.SAVED
    told = panel.everything_shown()
    assert not any(key in told for key in (KEY, FILE_KEY, VARIABLE_KEY))


def test_a_saved_key_stays_behind_when_the_address_changes(tmp_path: Path) -> None:
    panel = Panel(tmp_path)
    panel.set("key", KEY)
    panel.press("key.save")
    panel.set("profile.base_url", "http://192.0.2.9:1234/v1")
    assert "is for http://localhost:1234, so it is not sent to http://192.0.2.9:1234" in panel.row("key").note
    panel.set("key", OTHER_KEY)
    assert "key.save" not in panel.enabled  # the settings file still has the other server
    panel.set("key", "")
    assert panel.apply() == SAVED
    assert panel.keys == {"LM Studio": {"key": KEY, "server": "http://localhost:1234"}}


def test_a_key_is_saved_for_the_address_that_this_program_uses(tmp_path: Path) -> None:
    panel = Panel(tmp_path, environ={BASE_URL_VARIABLE: "http://gw.example:9/v1"})
    panel.set("key", KEY)
    panel.press("key.save")
    assert panel.keys == {"LM Studio": {"key": KEY, "server": "http://gw.example:9"}}
    assert "Saved for http://gw.example:9." in panel.row("key").help


def test_a_key_file_that_is_broken_is_told_and_not_overwritten(tmp_path: Path) -> None:
    panel = Panel(tmp_path, is_open=False)
    panel.keys_file.write_text("{", encoding="utf-8")
    panel.controller.open()
    assert "provider_keys.json is not valid JSON" in panel.row("key").note
    panel.set("profile.default_model", "m")
    panel.set("key", KEY)
    message = panel.apply()
    assert message.startswith(f"{SAVED} But the key of 'LM Studio' was not saved: provider_keys.json")
    assert panel.state.tone is Tone.BAD
    assert panel.settings.profile().default_model == "m"
    assert panel.row("key").typed
    assert panel.keys_file.read_text(encoding="utf-8") == "{"
    assert panel.clicked == [{("profiles", "LM Studio", "default_model")}]


def test_an_address_without_a_server_leaves_no_hole_in_the_text(tmp_path: Path) -> None:
    profile: JsonObject = {"name": "P", "base_url": "http://", "api_key_env": "MY_KEY"}
    panel = Panel(tmp_path, {"active_profile": "P", "profiles": [profile]}, environ={"MY_KEY": KEY})
    assert "It goes to this address." in panel.row("key").help


def test_the_password_in_an_address_is_not_shown(tmp_path: Path) -> None:
    address = f"http://user:{FILE_KEY}@h:1/v1"
    panel = Panel(tmp_path, {"profiles": [{"name": "P", "base_url": address}]})
    shown = panel.row("profile.base_url").value
    assert shown == "http://user:[redacted]@h:1/v1"
    panel.set("profile.default_model", "m")
    panel.apply()
    assert panel.settings.profile().config.base_url == address
    panel.set("profile.base_url", f"{shown}/x")
    assert "Type the whole address" in panel.row("profile.base_url").problem
    assert FILE_KEY not in panel.everything_shown()


# ------------------------------------------------------------------ Test and Find models


async def test_find_the_models_and_choose_one(tmp_path: Path, server: FakeServer) -> None:
    panel = Panel(tmp_path, _at(server))
    host = server.base_url.split("/")[2]
    assert panel.row("check").help == "Not tested yet."
    assert panel.row("profile.default_model").buttons[0].label == f"Find models on {host}"
    panel.press("check.find")
    assert panel.row("check").help == f"Asking {host}..."
    assert await _checked(panel) == f"2 models on {host}."
    options = panel.row("profile.default_model").options
    assert [option.value for option in options] == ["", "qwen", "gemma:latest"]
    panel.set("profile.default_model", "qwen")
    assert panel.row("profile.default_model").options == options
    panel.press("check.test")
    assert await _checked(panel) == f"Connected to {host}, which has the model."
    assert panel.row("check").tone is Tone.GOOD
    assert panel.apply() == SAVED
    assert panel.row("check").help.startswith("Connected")  # it is still about the same server
    assert {(request.method, request.path) for request in server.requests} == {("GET", "/v1/models")}
    assert len(server.requests) == 2


async def test_nothing_is_sent_to_a_typed_address_until_a_button_names_it(
    tmp_path: Path, server: FakeServer
) -> None:
    panel = Panel(tmp_path, environ={"OPENAI_API_KEY": VARIABLE_KEY})
    panel.set("provider", "OpenAI")
    panel.set("profile.base_url", server.base_url)
    panel.set("key", KEY)
    panel.go(Tab.GENERAL).go(Tab.MODEL)
    await asyncio.sleep(0)
    assert not server.requests
    host = server.base_url.split("/")[2]
    assert panel.row("check").buttons[0].label == f"Test {host}"
    panel.press("check.test")
    await _checked(panel)
    (request,) = server.requests
    assert request.headers["Authorization"] == f"Bearer {KEY}"  # the typed one, and no other

    panel.set("key", "")
    panel.press("check.test")
    await _checked(panel)
    assert "Authorization" not in server.requests[-1].headers  # that of OpenAI stays at home
    panel.set("profile.base_url", "http://")
    assert not {"check.test", "check.find"} & panel.enabled


async def test_a_button_that_cannot_name_its_server_sends_nothing(tmp_path: Path, server: FakeServer) -> None:
    """For aiohttp, the sign U+3002 in a host is a dot. Another letter can look like one of the real host."""
    port = server.base_url.split(":")[2]
    profile: JsonObject = {**A, "base_url": f"http://127\u30020\u30020\u30021:{port}", "api_key": FILE_KEY}
    panel = Panel(tmp_path, {"profiles": [profile]})
    assert not {"check.test", "check.find"} & panel.enabled
    panel.set("profile.base_url", "https://\u0430pi.openai.com/v1")
    assert panel.row("check").buttons[0].label == "Test xn--pi-6kc.openai.com"
    assert "It goes to https://xn--pi-6kc.openai.com." in panel.row("key").help
    assert not server.requests


async def test_a_result_is_forgotten_when_another_program_changes_the_address(
    tmp_path: Path, server: FakeServer
) -> None:
    panel = Panel(tmp_path, _at(server))
    panel.press("check.find")
    await _checked(panel)
    panel.controller.leave()
    panel.write({"active_profile": "Local", "profiles": [{**A, "name": "Local"}]})
    panel.controller.open()
    assert panel.row("check").help == "Not tested yet."
    assert not panel.row("profile.default_model").options


async def test_one_check_at_a_time_and_it_can_be_stopped(tmp_path: Path, server: FakeServer) -> None:
    server.script("GET", "/v1/models", Script(delay_s=3600))
    panel = Panel(tmp_path, _at(server))
    panel.press("check.test")
    first = panel.controller.check_task
    assert first is not None
    assert not {"check.test", "check.find"} & panel.enabled
    await until(lambda: bool(server.requests))
    panel.press("check.stop")
    assert panel.row("check").help == "Not tested yet."
    server.script("GET", "/v1/models", Script(body=MODELS))
    panel.press("check.find")
    assert (await _checked(panel)).startswith("2 models")
    assert first.cancelled()
    assert len(server.requests) == 2


@pytest.mark.parametrize("key", ["profile.base_url", "profile.kind", "key", "provider"])
async def test_a_result_is_forgotten_when_it_is_about_something_else(
    tmp_path: Path, server: FakeServer, key: str
) -> None:
    values = {"profile.base_url": "http://x/v1", "profile.kind": "anthropic", "key": KEY, "provider": "B"}
    panel = Panel(tmp_path, _at(server))
    panel.press("check.find")
    await _checked(panel)
    panel.set(key, values[key])
    assert panel.row("check").help == "Not tested yet."
    assert not panel.row("profile.default_model").options
    panel.press("discard") if "discard" in panel.enabled else None
    server.script("GET", "/v1/models", Script(delay_s=3600))
    panel.press("check.find")
    task = panel.controller.check_task
    assert task is not None
    panel.set(key, values[key])
    assert panel.controller.check_task is None
    await asyncio.wait([task])
    assert task.cancelled()
    assert panel.row("check").help == "Not tested yet."


# ------------------------------------------------------------------ the memory of LM Studio


IN_LM_STUDIO = json.dumps({"data": [{"id": "qwen", "object": "model", "owned_by": "organization_owner"}]})
LOADED = json.dumps({"models": [{"key": "qwen", "loaded_instances": [{"id": "qwen", "config": {}}]}]})
NOT_ASKED = "Not asked yet."


@pytest_asyncio.fixture
async def studio(server: FakeServer) -> FakeServer:
    """LM Studio on another port than the usual one, with a model in its memory."""
    server.script("GET", "/v1/models", Script(body=IN_LM_STUDIO))
    server.script("GET", "/api/v1/models", Script(body=LOADED))
    server.script("POST", "/api/v1/models/unload", Script(body='{"instance_id": "qwen"}'))
    return server


def _paths(server: FakeServer) -> list[str]:
    return [request.path for request in server.requests]


async def _asked(panel: Panel) -> str:
    """What the panel says about the memory when the question that runs has its answer."""
    await _checked(panel)
    return panel.row("memory").help


def test_the_memory_is_only_offered_where_lm_studio_usually_is(tmp_path: Path) -> None:
    """The window asks nobody to find out."""
    panel = Panel(tmp_path)
    row = panel.row("memory")
    assert (panel.row("provider").value, row.help) == ("LM Studio", NOT_ASKED)
    assert [button.label for button in row.buttons] == ["See what is loaded on localhost:1234"]
    for name in ("Ollama", "OpenAI", "Anthropic"):
        panel.set("provider", name)
        assert "memory" not in panel.rows
    panel.set("provider", "LM Studio")
    for key, value in (("base_url", "http://gpu:1234/v1"), ("kind", "anthropic")):
        panel.set(f"profile.{key}", value)
        assert "memory" not in panel.rows
        panel.press("discard")
        assert "memory" in panel.rows


async def test_another_server_is_never_asked_for_its_memory(tmp_path: Path, server: FakeServer) -> None:
    panel = Panel(tmp_path, _at(server))
    for button in ("check.test", "check.find"):
        panel.press(button)
        await _checked(panel)
        assert "memory" not in panel.rows
    assert _paths(server) == ["/v1/models"] * 2


async def test_test_also_says_what_lm_studio_has_loaded(tmp_path: Path, studio: FakeServer) -> None:
    panel = Panel(tmp_path, _at(studio))
    assert "memory" not in panel.rows
    host = studio.base_url.split("/")[2]
    panel.press("check.test")
    assert panel.row("check").help == f"Asking {host}..."
    assert await _asked(panel) == f"1 model is in the memory of {host}."
    assert _paths(studio) == ["/v1/models", "/api/v1/models"]
    row = panel.row("memory:qwen")
    assert (row.kind, row.label, row.help) == (Kind.ITEM, "qwen", "Loaded.")
    assert [button.label for button in row.buttons] == ["Free memory"]


async def test_free_the_memory_after_a_second_click(tmp_path: Path, studio: FakeServer) -> None:
    panel = Panel(tmp_path, _at(studio))
    panel.press("check.test")
    await _checked(panel)
    host = studio.base_url.split("/")[2]
    panel.press("memory.free:qwen")
    asked = panel.question
    assert asked is not None
    assert asked.key == "memory:qwen"
    assert asked.question is not None
    assert f'Another program could be using "qwen" on {host}' in asked.question.text
    panel.press("cancel")
    panel.press("memory.free:qwen")
    await asyncio.sleep(0)
    assert len(studio.requests) == 2  # those of the test

    studio.script("GET", "/api/v1/models", Script(body='{"models": []}'))
    panel.press("confirm")
    assert panel.row("memory").help == f"Asking {host}..."
    assert "memory:qwen" not in panel.rows
    said = '"qwen" is out of the memory. LM Studio loads it again when a message needs it.'
    assert await _asked(panel) == said
    assert panel.row("memory").tone is Tone.GOOD
    assert _paths(studio)[2:] == ["/api/v1/models/unload", "/api/v1/models"]
    assert studio.requests[2].body == {"instance_id": "qwen"}
    assert panel.row("check").help.startswith("Connected")  # that is as it was
    assert not {"apply", "discard"} & panel.enabled  # nothing of the settings changed


async def test_what_was_loaded_is_forgotten_when_the_user_leaves(tmp_path: Path, studio: FakeServer) -> None:
    """The next message can load a model. That the server is LM Studio stays true."""
    panel = Panel(tmp_path, _at(studio))
    panel.press("check.test")
    await _checked(panel)
    panel.controller.leave()
    panel.controller.open()
    assert panel.row("memory").help == NOT_ASKED
    assert "memory:qwen" not in panel.rows
    assert panel.row("profile.default_model").options  # the models found are the same
    panel.press("memory.look")
    assert "check.test" not in panel.enabled  # one question at a time
    assert (await _asked(panel)).startswith("1 model is")
    panel.set("provider", "B")  # another provider, at the same address
    assert "memory" not in panel.rows


async def test_a_question_about_the_memory_can_be_stopped(tmp_path: Path, studio: FakeServer) -> None:
    panel = Panel(tmp_path, _at(studio))
    panel.press("check.test")
    await _checked(panel)
    studio.script("GET", "/api/v1/models", Script(delay_s=3600))
    panel.press("memory.look")
    task = panel.controller.check_task
    assert task is not None
    panel.press("memory.stop")
    assert panel.controller.check_task is None
    await asyncio.wait([task])
    assert task.cancelled()
    assert panel.row("memory").help == NOT_ASKED
    assert panel.row("check").help.startswith("Connected")


async def test_the_memory_is_asked_with_the_key_that_is_typed(tmp_path: Path, studio: FakeServer) -> None:
    panel = Panel(tmp_path, _at(studio))
    panel.set("key", KEY)
    panel.press("check.test")
    await _checked(panel)
    panel.press("memory.free:qwen")
    panel.press("confirm")
    await _checked(panel)
    assert [request.headers["Authorization"] for request in studio.requests] == [f"Bearer {KEY}"] * 4
    assert KEY not in panel.everything_shown()


async def test_closing_the_window_ends_the_check(tmp_path: Path, server: FakeServer) -> None:
    server.script("GET", "/v1/models", Script(delay_s=3600))
    panel = Panel(tmp_path, _at(server))
    panel.press("check.test")
    count = len(panel.view.states)
    ending = panel.controller.close()
    assert ending is not None
    await asyncio.wait([ending])
    assert ending.cancelled()
    assert len(panel.view.states) == count
