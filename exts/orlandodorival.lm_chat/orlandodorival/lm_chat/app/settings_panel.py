# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings panel does, without its drawing (LMCHAT-128, LMCHAT-130). Kit-free.

``SettingsController`` holds what the user changed and has not applied. After each click it gives a
``PanelState`` (``app.panel_state``) to a ``SettingsView``, which only draws it. The clicks come back through
five methods: ``open``, ``leave``, ``choose_tab``, ``edit`` with the key of a row, and ``press`` with the id
of a button. The settings themselves are a list, in ``_panel_settings``.

The settings file:
    - The panel shows the file, and not the settings that the window uses: those have the environment
      variables in them. A variable that wins over a setting is told next to it.
    - Nothing is written until Apply. Then ``SettingsStore.change`` writes only what the user changed, onto
      what the file has at that moment (``_settings_rebase``). If another program changed one of the same
      fields meanwhile, nothing is written: the panel shows the new value, and says what the user had.
    - If the write fails, everything that was typed is still there.
    - What takes protection away asks for a second click, with the risk (``Setting.risk``). So does a new or
      changed command of an MCP server, and one that is turned on. The other way needs one click. The second
      click of a double click is none of them (``DOUBLE_CLICK_S``).

Providers (``_panel_profiles``): the one in the list is the one that Apply puts in use. So "Remove" takes out
the one on the screen, unless it is the one that the file has in use.

Keys (``app.provider_keys``): "Save key" and "Remove key" act at once. Apply saves a typed key too, after the
address that it is for. No state, message, log line or ``repr`` has a key. The controller forgets the typed
one when it is saved, when another provider is chosen, and when the user leaves the panel.
``PanelState.typed`` says which ones it still has.

This window (``_panel_waiting``): what the file allows and the window does not use yet has a row of its own,
with a button.

The server of the model (``_panel_check``): only a click on "Test", "Find models", "See what is loaded" or
"Free memory" contacts it. The last two are for LM Studio.

Only the clicks of the user may call this module, never a tool or a message of a model or of an MCP client.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Protocol

from ..domain.errors import ConfigError
from ..live_server.port import Clock, SystemClock
from ..providers.base import ChatProvider, ProviderConfig
from ..providers.presets import create_provider
from ..tools._text import one_line
from ..tools.mcp import McpServerConfig, McpServerState
from ._panel_check import CheckPanel
from ._panel_live import add_live_setup, add_live_status
from ._panel_page import CONFIRM, Asked, Page, quoted
from ._panel_profiles import (
    PRESETS,
    as_it_comes,
    checked_name,
    free_name,
    is_cloud,
    is_usual_lm_studio,
    new_at_address,
    planned,
    server_of,
)
from ._panel_servers import (
    SERVER_RISK,
    SERVERS_RISK,
    ServerForm,
    add_server_list,
    command_line,
    what_starts,
)
from ._panel_settings import SETTINGS, Setting
from ._panel_waiting import add_waiting, options_in_use
from ._settings_merge import PROFILE_CHANGES
from ._settings_rebase import Path as FieldPath
from ._settings_rebase import changed, rebase
from .environment import (
    BASE_URL_VARIABLE,
    PROVIDER_VARIABLE,
    SETTINGS_PATH_VARIABLE,
    apply_environment,
    variable,
)
from .live import LiveController
from .live_setup import file_setup_lines
from .model_check import host_of
from .panel_state import Button, Kind, Option, PanelState, Row, Tab, Tone
from .provider_keys import ProviderKeys
from .settings import (
    AppSettings,
    KeySource,
    ProviderProfile,
    SettingsEdit,
    SettingsLoad,
    SettingsStore,
    default_settings,
    shown_server,
)
from .settings_file import problems
from .settings_in_use import Waiting

__all__ = ["DOUBLE_CLICK_S", "ONE_RUN", "SettingsController", "SettingsView"]

_LOG = logging.getLogger(__name__)

ONE_RUN = (
    "Not here, because it belongs to one run: the scene to open, the question, where to save and the JSON "
    "output of the command line and of lmchat-mcp, and whether Omniverse opens the window and connects at "
    "the start."
)
DOUBLE_CLICK_S = 0.5
"""How long a question takes no yes: its button can come up right under a double click."""
_APPLIES = "Applies to the window, the command line and MCP."
_SAVED = "Saved for the window, the command line and MCP."
_USED = "This window uses it from your next message on."
_RESTORE = (
    "Everything on this tab goes back to how LM Chat comes. Your keys, your chats, the providers that you "
    "added and your MCP servers stay."
)
_CHANGED = "Another program changed this meanwhile."
_IN_USE = "Nothing was saved: another program is changing the settings. Try again."
_OTHER_SERVERS = (
    "Nothing was saved: another program changed the MCP servers meanwhile, and this turns all of them on. "
    "Look at the list on the tab MCP, and turn them on there again."
)
_OTHER_PROGRAMS = "Another program changed the servers meanwhile, so turn them on again if you want them."
_SETTING = {setting.key: setting for setting in SETTINGS}
_NAME_KEY = "profile.name"


class SettingsView(Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def show_settings(self, state: PanelState) -> None:
        """Draw ``state``. Each widget then shows the value of its row, also if the user just changed it."""
        ...


class _ConflictError(Exception):
    """Another program changed what the user changed too, or what that would do. The text is for the user."""


class SettingsController:
    """The settings panel, as the user goes through it. Has no omni.ui code."""

    def __init__(
        self,
        *,
        settings_path: Path | None = None,
        live: LiveController | None = None,
        mcp_servers: Callable[[], Iterable[McpServerState]] = tuple,
        change_settings: Callable[[SettingsEdit], SettingsLoad] | None = None,
        on_saved: Callable[[], str | None] | None = None,
        waiting: Callable[[], tuple[Waiting, ...]] = tuple,
        use_waiting: Callable[[Waiting], None] | None = None,
        refuses_temperature: Callable[[str, float], bool] | None = None,
        environ: Mapping[str, str] | None = None,
        provider_factory: Callable[[ProviderConfig], ChatProvider] = create_provider,
        clock: Clock | None = None,
    ) -> None:
        """Take the parts. Nothing is read until ``open``.

        ``settings_path`` None is the user's settings file. ``live`` is the MCP server for the open stage.
        ``mcp_servers`` gives how the servers of the chat are doing now (``StatusProbe.mcp_servers``).

        These two are how this window gets to use what the user clicked. Without them it uses the change the
        next time it reads the files. ``change_settings`` takes the place of ``SettingsStore.change``: the
        same argument, result and errors, for the same file. What the edit gives to the settings of the file
        is what the user clicked, and nothing else. ``on_saved`` is called after Apply and after a click that
        saves or removes a key, when the files are written. It can return what else to tell the user.

        ``waiting`` gives what the files say and this window does not use, as of now. It is called when the
        panel opens and after each of those clicks. ``use_waiting`` uses one of them in this window, because
        the user clicked on it. ``refuses_temperature`` says whether the model of this window refused that
        temperature of the profile with that name.
        """
        self._settings_path = settings_path
        self._live = live
        self._running_servers = mcp_servers
        self._change_settings = change_settings
        self._on_saved = on_saved
        self._find_waiting = waiting
        self._use_waiting = use_waiting
        self._refuses_temperature = refuses_temperature
        self._waiting: tuple[Waiting, ...] = ()
        self._environ = os.environ if environ is None else environ
        self._check = CheckPanel(provider_factory, self._show)
        self._view: SettingsView | None = None
        self._is_open = False
        self._store: SettingsStore | None = None  # None until the file was read
        self._load = SettingsLoad(default_settings(), None)
        self._draft = self._load.settings
        self._origins: dict[str, str] = {}  # the profiles with a new name: the one that the file has
        self._typed: dict[str, str] = {}  # by the key of the row: its text, if it was typed
        self._problems: dict[str, str] = {}  # by the key of the row: why that text is not valid
        self._notes: dict[FieldPath, str] = {}  # what another program changed
        self._key = ""  # typed for the provider on the screen
        self._saved_keys = self._draft  # the settings of the file, with the saved keys
        self._in_use = self._draft  # the same, with the variables for the provider and its address
        self._variable_problem = ""
        self._file_problems: tuple[str, ...] = ()
        self._tab = Tab.MODEL
        self._adding = False
        self._form: ServerForm | None = None
        self._clock = clock or SystemClock()
        self._asked: Asked | None = None
        self._asked_at = 0.0
        self._message: tuple[str, Tone] | None = None
        self._page = Page(None, self._cancel)
        self._state = PanelState(self._tab, (), "", Tone.PLAIN, ())
        self._live_is_on = live is not None and live.state.on
        if live is not None:
            live.on_change = self._live_changed

    # ------------------------------------------------------------------ for the window

    @property
    def state(self) -> PanelState:
        """What the panel shows now."""
        return self._state

    @property
    def check_task(self) -> asyncio.Task[None] | None:
        """The task that asks the server of the model, while it runs."""
        return self._check.task

    def bind_view(self, view: SettingsView | None) -> None:
        """Show everything in ``view`` from now on, while the panel is open."""
        self._view = view
        self._show()

    def open(self) -> None:
        """The user opens the panel: read the file again. What was changed and not applied is still there."""
        self._is_open = True
        self._message = None
        self._look_for_waiting()
        self._read()
        self._show()

    def leave(self, *, typed_stays: bool = False) -> None:
        """The user goes back to the chat. A key does not stay behind, neither a typed one nor the token.

        The window gets one more state, without them, and until ``open`` no click does anything.

        ``typed_stays``: it was not the user, but a question that takes the place of the panel for a moment.
        Then a key that is typed stays until they are back. The token goes, because one click shows it again.
        """
        self._asked = None
        if not typed_stays:
            self._key = ""
            if self._form is not None:
                self._form.forget_value()
        self._check.stop()
        if self._live is not None and self._live.state.token_is_shown:
            self._live.show_token(shown=False)
        self._show()
        self._is_open = False

    def choose_tab(self, tab: Tab) -> None:
        """The user goes to ``tab``."""
        self._tab = tab
        self._asked = None
        self._show()

    def edit(self, key: str, value: str | bool) -> None:
        """The user typed or chose ``value`` in the row ``key``."""
        self._do(self._page.edit_of(key, value))

    def press(self, button: str) -> None:
        """The user pressed the button with this id. One that is not on the screen any more does nothing."""
        if button == CONFIRM and self._clock.time() - self._asked_at < DOUBLE_CLICK_S:
            return
        self._do(self._page.press_of(button))

    def close(self) -> asyncio.Task[None] | None:
        """The window goes away. Returns the task that still closes a connection, if there is one."""
        self._view = None
        self.leave()
        if self._live is not None:
            self._live.on_change = None
        return self._check.stop()

    def _do(self, action: Callable[[], None] | None) -> None:
        if action is None or not self._is_open:
            return
        self._message = self._asked = None
        try:
            action()
        except (ValueError, ConfigError) as error:  # the text is for the user
            self._complain(str(error))
        self._show()

    def _complain(self, text: str) -> None:
        self._message = text, Tone.BAD

    def mcp_servers_changed(self) -> None:
        """An MCP server of the chat got up, or failed: show how they are doing now."""
        self._show()

    def _live_changed(self) -> None:
        """The server for the open stage tells something new.

        A question of another AI has a button that turns the server off, and writes that into the file.
        """
        on = self._live is not None and self._live.state.on
        if on != self._live_is_on:
            self._live_is_on = on
            if self._is_open and on != self._base.live_server.enabled:
                self._read()
        self._show()

    def _show(self) -> None:
        """Boundary of the UI: what the window cannot draw must not end a click."""
        if not self._is_open:
            return
        try:
            self._state = self._build()
            if self._view is not None:
                self._view.show_settings(self._state)
        except Exception:
            _LOG.exception("LM Chat could not show the settings")

    # ------------------------------------------------------------------ the files

    @property
    def _base(self) -> AppSettings:
        """The settings of the file, as the panel read them last."""
        return self._load.settings

    def _read(self) -> None:
        """Read both files, and bring what the user changed onto what the settings file has now.

        A click that waits for a second one is forgotten: it was about what the panel showed until now.
        """
        self._asked = None
        seen = self._where_a_key_goes()
        try:
            store = SettingsStore(self._settings_path)
            with problems() as found:
                load = store.read()
        except ConfigError as error:
            self._complain(f"The settings cannot be read: {error}.")
            return
        if self._store is None:
            self._draft = load.settings
        else:
            mine = self._draft
            self._draft, conflicts = rebase(self._base, mine, load.settings)
            self._note_conflicts(conflicts, mine)
            self._forget_old_texts(mine)
            others = load.settings.mcp_servers != self._base.mcp_servers
            if others and what_starts(load.settings, self._draft):  # not what the user saw when they clicked
                self._draft = replace(self._draft, use_mcp_servers=False)
                self._notes["use_mcp_servers",] = _OTHER_PROGRAMS
        self._store, self._load = store, load
        self._file_problems = tuple(problem.removeprefix("settings: ") for problem in found)
        names = {profile.name for profile in self._draft.profiles}
        # Without the old name: if another program changed that profile, it stays, and the other one is new.
        self._origins = {
            name: old for name, old in self._origins.items() if name in names and old not in names
        }
        self._saved_keys = ProviderKeys(store).add_to(load.settings)
        self._in_use = self._with_variables(load.settings)
        self._keep_key_only_for(seen)

    def _note_conflicts(self, conflicts: Iterable[FieldPath], mine: AppSettings) -> None:
        """Where both sides changed something, the file wins, and the user reads what they had."""
        for path in conflicts:
            setting = _setting_at(path)
            had = ""
            if setting is not None:
                value = setting.read(mine.profile(path[1]) if setting.of_profile else mine)
                had = f" You had: {setting.words(value)}."
            self._notes[path] = f"{_CHANGED}{had}"
        if conflicts:
            labels = dict.fromkeys(map(_label, conflicts))
            self._complain(
                f"Nothing was saved: another program changed {', '.join(labels)} meanwhile. You see what the "
                "file has now. Change it again if you want, and press Apply."
            )

    def _forget_old_texts(self, mine: AppSettings) -> None:
        """Forget the texts of ``mine`` whose value another program changed: the row shows the new one."""
        now = self._draft
        if now.active_profile != mine.active_profile or not (now.has_profile and mine.has_profile):
            self._forget_typed(Tab.MODEL)
        elif now.profile().config != mine.profile().config:
            self._check.forget()  # it was about another server
        for key in [key for key in self._typed if key in _SETTING]:
            setting = _SETTING[key]  # not one of a profile, if there is none: they are forgotten above
            pair = (mine.profile(), now.profile()) if setting.of_profile else (mine, now)
            if setting.read(pair[0]) != setting.read(pair[1]):
                self._forget_text(key)

    def _with_variables(self, settings: AppSettings) -> AppSettings:
        """The provider that this program uses, and its address: the variables can say another one."""
        names = (PROVIDER_VARIABLE, BASE_URL_VARIABLE)
        self._variable_problem = ""
        try:
            return apply_environment(settings, {name: variable(name, self._environ) for name in names})
        except ConfigError as error:
            self._variable_problem = f"{error}."
            return settings

    # ------------------------------------------------------------------ changes

    def _change(self, setting: Setting, raw: str | bool) -> None:
        """The user typed or chose ``raw``."""
        self._notes.pop(self._path(setting), None)
        if setting.kind in (Kind.SWITCH, Kind.CHOICE):
            value = raw if isinstance(raw, bool) else setting.parse(raw)
            risk = setting.risk if value == setting.risky else ""
            programs = (
                "" if setting.of_profile else what_starts(self._draft, setting.write(self._draft, value))
            )
            if risk or programs:
                label = "Turn it on" if value is True else setting.words(value)
                put = partial(self._put, setting, value)
                self._ask(Asked(setting.key, risk or SERVERS_RISK, label, put, programs))
            else:
                self._put(setting, value)
            return
        self._typed[setting.key] = str(raw)
        self._problems.pop(setting.key, None)
        try:
            self._put(setting, setting.parse(str(raw)))
        except ValueError as error:
            self._problems[setting.key] = str(error)

    def _path(self, setting: Setting) -> FieldPath:
        return ("profiles", self._draft.active_profile, *setting.path) if setting.of_profile else setting.path

    def _put(self, setting: Setting, value: object) -> None:
        if not setting.of_profile:
            self._draft = setting.write(self._draft, value)
            return
        before = self._draft.profile()
        after: ProviderProfile = setting.write(before, value)
        if self._in_file(before.name) is None:
            names, after = after.api_key_env, new_at_address(before, after)
            if after.api_key_env != names:  # the row shows them, and not what was typed for the other server
                self._forget_text("profile.api_key_env")
        self._draft = self._draft.with_profile(after)
        self._check.forget(
            only_text=before.config == after.config and before.api_key_env == after.api_key_env
        )

    def _ask(self, asked: Asked) -> None:
        self._asked, self._asked_at = asked, self._clock.time()

    def _cancel(self) -> None:
        """Everything is as before the click that asked."""

    def _in_file(self, name: str) -> ProviderProfile | None:
        """What the file has of the profile ``name`` of the draft, maybe with another name."""
        origin = self._origins.get(name, name)
        return next((profile for profile in self._base.profiles if profile.name == origin), None)

    def _is_in_use(self, name: str) -> bool:
        return self._origins.get(name, name) == self._base.active_profile

    def _choose_provider(self, name: str | bool) -> None:
        if name == "" and not self._draft.has_profile:  # "Choose one" is no provider
            return
        self._draft = replace(self._draft, active_profile=str(name))
        self._notes.pop(("active_profile",), None)
        self._forget_typed(Tab.MODEL)

    def _forget_text(self, key: str) -> None:
        """The row ``key`` shows its value again, and not what was typed."""
        self._typed.pop(key, None)
        self._problems.pop(key, None)

    def _forget_typed(self, tab: Tab) -> None:
        for key in [key for key in self._typed if _tab_of(key) is tab]:
            self._forget_text(key)
        if tab is Tab.MODEL:
            self._key = ""
            self._check.forget()

    def _start_adding(self) -> None:
        self._adding = not self._adding  # the second click puts the list away

    def _add_provider(self, preset: str | bool) -> None:
        made = PRESETS[str(preset)]
        made = replace(made, name=free_name(made.name, self._draft.profiles))
        self._draft = replace(self._draft, profiles=(*self._draft.profiles, made))
        self._adding = False
        self._choose_provider(made.name)

    def _rename_provider(self, raw: str | bool) -> None:
        old = self._draft.active_profile
        self._typed[_NAME_KEY] = str(raw)
        self._problems.pop(_NAME_KEY, None)
        try:
            name = checked_name(str(raw), (p.name for p in self._draft.profiles if p.name != old))
        except ValueError as error:
            self._problems[_NAME_KEY] = str(error)
            return
        profiles = (replace(p, name=name) if p.name == old else p for p in self._draft.profiles)
        self._draft = replace(self._draft, profiles=tuple(profiles), active_profile=name)
        self._origins[name] = self._origins.pop(old, old)

    def _remove_provider(self) -> None:
        rest = tuple(p for p in self._draft.profiles if p.name != self._draft.active_profile)
        # Without one in use, the user chooses again: the next one of the list can be on the internet.
        other = rest[0].name if self._base.has_profile else self._base.active_profile
        back = next((profile.name for profile in rest if self._is_in_use(profile.name)), other)
        self._draft = replace(self._draft, profiles=rest)
        self._choose_provider(back)

    def _restored(self, tab: Tab) -> AppSettings:
        """The draft with the settings of ``tab`` as LM Chat comes, without the providers."""
        usual, restored = default_settings(), self._draft
        for setting in SETTINGS:
            if setting.tab is tab and not setting.of_profile:
                restored = setting.write(restored, setting.read(usual))
        return restored

    def _ask_to_restore(self, tab: Tab) -> None:
        restored = self._restored(tab)
        programs = what_starts(self._draft, restored)
        texts = [_RESTORE]
        for setting in SETTINGS:  # LM Chat comes with Python, so this can take protection away too
            if setting.risk and setting.read(restored) == setting.risky != setting.read(self._draft):
                texts.append(f'This turns on "{setting.label}". {setting.risk}')
        if programs:
            texts.append(SERVERS_RISK)
        self._ask(Asked("restore", " ".join(texts), "Restore", partial(self._restore, tab), programs))

    def _restore(self, tab: Tab) -> None:
        """Everything of ``tab`` as LM Chat comes, except what the user made."""
        usual = default_settings()
        self._draft = self._restored(tab)
        self._forget_typed(tab)
        if tab is Tab.MODEL:
            self._draft = replace(self._draft, profiles=tuple(map(as_it_comes, self._draft.profiles)))
            if any(profile.name == usual.active_profile for profile in self._draft.profiles):
                self._choose_provider(usual.active_profile)

    def _discard(self) -> None:
        self._start_again()
        self._check.forget()

    def _start_again(self) -> None:
        """Nothing is changed any more."""
        self._draft = self._base
        self._origins, self._typed, self._problems, self._notes = {}, {}, {}, {}
        self._key = ""
        self._adding = False
        self._form = None

    # ------------------------------------------------------------------ Apply

    def _planned(self) -> AppSettings:
        return planned(self._base, self._draft, self._origins)

    @property
    def _has_changes(self) -> bool:
        form = self._form is not None and self._form.changed
        return form or bool(self._problems or self._key) or any(changed(self._base, self._draft))

    def _apply(self) -> None:
        if self._form is not None and self._form.changed:
            self._tab = Tab.MCP
            self._finish_form()
            if self._asked is not None:
                return
        if self._problems:
            key, problem = next(iter(self._problems.items()))
            self._tab = _tab_of(key)
            label = "Name" if key == _NAME_KEY else _SETTING[key].label
            self._complain(f"Nothing was saved. {label}: {problem}")
            return
        store, before, wanted = self._store, self._base, self._planned()
        if store is None:
            return
        seen = self._where_a_key_goes()

        def edit(now: AppSettings) -> AppSettings:
            merged, conflicts = rebase(before, wanted, now)
            if conflicts:
                raise _ConflictError(_IN_USE)
            if merged.use_mcp_servers and not now.use_mcp_servers and now.mcp_servers != before.mcp_servers:
                raise _ConflictError(_OTHER_SERVERS)
            return merged

        clicked = set(changed(before, wanted))
        troubles: list[str] = []
        if clicked:
            try:
                load = (self._change_settings or store.change)(edit)
            except _ConflictError as error:
                self._complain(str(error))
                self._read()
                for path in changed(before.mcp_servers, self._base.mcp_servers, ("mcp_servers",)):
                    self._notes[path] = _CHANGED
                return
            except ConfigError as error:
                self._complain(
                    f"Nothing was saved: {error}. What you changed is still here. Press Apply to try again."
                )
                return
            key, renamed = self._key, self._origins
            self._load = load
            self._start_again()
            self._key = key
            troubles += self._move_keys(store, before, renamed)
        if self._key and seen is not None:  # for what the user saw, whatever the file has now
            troubles += self._save_key(store, seen)
            self._keep_key_only_for(seen)
        self._finish(_SAVED if clicked or not troubles else "", troubles, clicked)

    def _move_keys(self, store: SettingsStore, before: AppSettings, renamed: Mapping[str, str]) -> list[str]:
        """See to the saved keys of the profiles with another name now, or gone. Returns what failed."""
        keys = ProviderKeys(store)
        names = {profile.name for profile in self._base.profiles}
        new_names = {old: new for new, old in renamed.items() if new in names}
        troubles: list[str] = []
        for old in {profile.name for profile in before.profiles} - names:
            try:
                if old in new_names:
                    keys.rename(old, new_names[old])
                else:
                    keys.remove(old)
            except ConfigError as error:
                troubles.append(f"{error}.")
        return troubles

    def _finish(self, text: str, troubles: list[str], clicked: Iterable[FieldPath] = ()) -> None:
        """Read the files again, and have this window use them. ``text`` "": nothing was saved."""
        self._message = None
        self._read()
        if troubles:
            self._complain(" But ".join(filter(None, (text, " ".join(troubles)))))
        elif self._message is None:
            self._message = text, Tone.GOOD
        self._follow_live({path[1] for path in clicked if path[0] == "live_server"})
        if not text or self._on_saved is None:
            return
        try:
            note = self._on_saved()
            if note and self._message == (text, Tone.GOOD):
                self._message = f"{text} {note}", Tone.GOOD
        except Exception:  # the files are written, whatever the window makes of them
            _LOG.exception("LM Chat could not use the new settings in this window")
            self._complain("Saved, but this window could not use it. Turn LM Chat off and on.")
        self._look_for_waiting()

    def _look_for_waiting(self) -> None:
        """See again what the files say and this window does not use."""
        try:
            self._waiting = self._find_waiting()
        except Exception:  # the settings can be seen and changed all the same
            _LOG.exception("LM Chat could not tell which settings this window does not use")
            self._waiting = ()

    def _use(self, item: Waiting) -> None:
        """The user clicked to use ``item`` in this window."""
        if self._use_waiting is not None:
            self._use_waiting(item)
            self._message = _USED, Tone.GOOD
        self._look_for_waiting()

    def _follow_live(self, clicked: set[str]) -> None:
        """Have the MCP server for the open stage do what the user clicked: turn it on or off, or its port."""
        if self._live is None or not clicked:
            return
        wanted = self._base.live_server
        if "enabled" not in clicked and not self._live.state.on:
            wanted = replace(wanted, enabled=False)  # another program wrote "on", and nobody clicked it here
        self._live.follow(wanted)

    # ------------------------------------------------------------------ keys

    def _shown_profile(self) -> tuple[ProviderProfile, bool]:
        """The provider on the screen, as Apply writes it and with its saved key.

        And whether the file has it already, at that server, so that a key can be saved for it.
        """
        profile = self._planned().profile()
        found = self._in_file(profile.name)
        if found is None:
            return profile, False
        saved = next((p.saved_key for p in self._saved_keys.profiles if p.name == found.name), None)
        settled = found.name == profile.name and server_of(found) == server_of(profile)
        return replace(profile, saved_key=saved), settled

    def _where_it_is_used(self, profile: ProviderProfile) -> ProviderProfile:
        """``profile`` at the address that this program uses: a variable can say another one."""
        is_in_use = self._in_use.has_profile and self._in_use.active_profile == profile.name
        if variable(BASE_URL_VARIABLE, self._environ) and is_in_use:
            address = self._in_use.profile().config.base_url
            return replace(profile, config=replace(profile.config, base_url=address))
        return profile

    def _where_a_key_goes(self) -> ProviderProfile | None:
        """The provider on the screen, at the server that a key typed now is for. None: there is none."""
        return self._where_it_is_used(self._shown_profile()[0]) if self._draft.has_profile else None

    def _keep_key_only_for(self, seen: ProviderProfile | None) -> None:
        """Forget the typed key if the screen has another provider or server now than ``seen``."""
        now = self._where_a_key_goes()
        if now is None or seen is None or (now.name, server_of(now)) != (seen.name, server_of(seen)):
            self._key = ""

    def _type_key(self, value: str | bool) -> None:
        if str(value) != self._key:
            self._key = str(value)
            self._check.forget()

    def _save_key(self, store: SettingsStore, profile: ProviderProfile) -> list[str]:
        """Save the typed key for ``profile``. Returns what failed."""
        try:
            ProviderKeys(store).save(profile, self._key)
        except ConfigError as error:
            return [f"{error}."]
        self._key = ""
        return []

    def _press_save_key(self) -> None:
        if self._store is not None and (profile := self._where_a_key_goes()) is not None:
            troubles = self._save_key(self._store, profile)
            self._finish("" if troubles else "The key is saved.", troubles)

    def _press_remove_key(self) -> None:
        if self._store is None:
            return
        troubles: list[str] = []
        try:
            ProviderKeys(self._store).remove(self._draft.active_profile)
        except ConfigError as error:  # one of the two files can be done
            troubles.append(f"{error}.")
        self._finish("" if troubles else "The key is removed.", troubles)

    def _to_check(self) -> tuple[ProviderConfig, str]:
        """The server, the key and the model on the screen, also before they are saved."""
        profile, _settled = self._shown_profile()
        config = profile.resolved_config(self._environ)
        if key := self._key.strip():
            if not key.isprintable():
                raise ValueError("The key has a line break or a hidden character. Copy it again.")
            config = replace(config, api_key=key)
        return config, profile.default_model

    # ------------------------------------------------------------------ MCP servers

    def _open_form(self, server: McpServerConfig | None) -> None:
        self._form = ServerForm(server)

    def _leave_form(self) -> None:
        self._form = None

    def _finish_form(self) -> None:
        """Take the server of the form into the draft, after a second click if its command line is new."""
        form = self._form
        if form is None or not form.changed:
            self._form = None
            return
        if form.old is not None and form.old not in self._draft.mcp_servers:
            raise ValueError(
                "Another program changed this server meanwhile. Press Cancel, and edit it again."
            )
        server = form.finish(s.name for s in self._draft.mcp_servers if s != form.old)
        take = partial(self._take, form.old, server)
        if form.runs_something_new(server):
            self._ask(Asked("server.done", SERVER_RISK, "Use this program", take, command_line(server)))
        else:
            take()

    def _take(self, old: McpServerConfig | None, server: McpServerConfig) -> None:
        servers = self._draft.mcp_servers
        servers = (*servers, server) if old is None else tuple(server if s == old else s for s in servers)
        self._draft = replace(self._draft, mcp_servers=servers)
        self._notes.pop(("mcp_servers", server.name), None)
        self._form = None

    def _remove_server(self, name: str) -> None:
        self._draft = self._draft.without_mcp_server(name)
        self._form = None

    # ------------------------------------------------------------------ what is shown

    def _build(self) -> PanelState:
        page = self._page = Page(self._asked, self._cancel)
        text, tone = self._message or (_APPLIES, Tone.PLAIN)
        if self._store is None:
            page.add(Row("file", Kind.NOTE, buttons=(page.button("read", "Read it again", self.open),)))
            return PanelState(self._tab, tuple(page.rows), text, tone, ())
        if self._tab is Tab.MODEL:
            self._model_rows(page)
        elif self._tab is Tab.MCP and self._form is not None:
            self._form_rows(page, self._form)
        elif self._tab is Tab.MCP:
            self._mcp_rows(page)
        else:
            for setting in SETTINGS:
                if setting.tab is self._tab:
                    self._row(page, setting)
        if self._tab is Tab.GENERAL:
            self._file_rows(page)
        if self._form is None or self._tab is not Tab.MCP:
            button = page.button("restore", "Restore this tab", partial(self._ask_to_restore, self._tab))
            help_text = "Keeps your chats and your keys."
            page.add(Row("restore", Kind.NOTE, "Factory settings", help_text, buttons=(button,)))
        changes = self._has_changes
        buttons = (
            page.button("discard", "Discard", self._discard, enabled=changes),
            page.button("apply", "Apply", self._apply, enabled=changes),
        )
        return PanelState(self._tab, tuple(page.rows), text, tone, buttons, self._typed_secrets)

    @property
    def _typed_secrets(self) -> tuple[str, ...]:
        value = () if self._form is None else self._form.typed_secrets
        return ("key", *value) if self._key else value

    def _row(
        self,
        page: Page,
        setting: Setting,
        *,
        note: str = "",
        options: tuple[Option, ...] = (),
        buttons: tuple[Button, ...] = (),
    ) -> None:
        """The row of ``setting``. The rest is what only the caller knows."""
        now: object = self._draft.profile() if setting.of_profile else self._draft
        saved: object = self._in_file(self._draft.active_profile) if setting.of_profile else self._base
        wins = variable(setting.variable, self._environ) if setting.variable else ""
        if setting.of_profile and self._in_use.active_profile != self._draft.active_profile:
            wins = ""  # the variable is for the provider that this program uses
        notes = (
            self._notes.get(self._path(setting), ""),
            _wins(setting.variable) if wins else "",
            note,
        )
        row = Row(
            setting.key,
            setting.kind,
            setting.label,
            setting.help,
            self._typed.get(setting.key, setting.show(setting.read(now))),
            "" if saved is None else setting.show(setting.read(saved)),
            options or options_in_use(setting.options, self._waiting, setting.path[0]),
            setting.placeholder,
            setting.valid,
            self._problems.get(setting.key, ""),
            " ".join(filter(None, notes)),
            setting.risk,
            buttons=buttons,
        )
        page.add(row, partial(self._change, setting))
        if not setting.of_profile:
            self._waiting_rows(page, setting.path[0])

    def _waiting_rows(self, page: Page, *fields: str) -> None:
        add_waiting(page, self._waiting, fields, self._use, self._ask)

    def _model_rows(self, page: Page) -> None:
        self._provider_rows(page)
        if not self._draft.has_profile:
            return  # there is nothing to show of a provider until the user chooses one
        profile, settled = self._shown_profile()
        name = self._draft.active_profile
        note = ""
        if self._in_file(name) is not None and self._in_file(profile.name) is None:
            note = (
                f"Apply saves this as a new provider, {quoted(profile.name)}. The usual one stays as it is."
            )
        host = host_of(profile.config.base_url)
        # Without a server that can be named, nothing is sent: the button could not say where to.
        valid = "profile.base_url" not in self._problems and bool(server_of(profile))
        self._row(page, _SETTING["profile.base_url"], note=note)
        find = self._check.find_button(page, host, self._to_check, enabled=valid)
        self._row(page, _SETTING["profile.default_model"], options=self._check.options, buttons=(find,))
        self._key_row(page, self._where_it_is_used(profile), settled=settled)
        self._check.add_row(page, host, self._to_check, enabled=valid)
        is_usual = valid and is_usual_lm_studio(profile)
        self._check.add_memory(page, host, self._to_check, self._ask, is_usual=is_usual)
        page.heading("answers", "Answers")
        self._row(page, _SETTING["profile.temperature"], note=self._note_about_temperature(profile))
        for key in ("max_output_tokens", "context_window"):
            self._row(page, _SETTING[f"profile.{key}"])
        page.heading("connection", "More about this provider")
        help_text = "For the list, and for --provider in the command line."
        typed, problem = self._typed.get(_NAME_KEY, name), self._problems.get(_NAME_KEY, "")
        in_file = self._in_file(name)
        saved = "" if in_file is None else in_file.name
        page.add(
            Row(_NAME_KEY, Kind.TEXT, "Name", help_text, typed, saved, problem=problem), self._rename_provider
        )
        for key in ("kind", "api_key_env", "request_timeout_s", "connect_timeout_s"):
            self._row(page, _SETTING[f"profile.{key}"])

    def _note_about_temperature(self, profile: ProviderProfile) -> str:
        """Whether the model refused the temperature on the screen, as far as this window knows.

        With another server or model on the screen, nobody knows yet.
        """
        saved, value = self._in_file(profile.name), profile.temperature
        if saved is None or value is None or self._refuses_temperature is None:
            return ""
        is_same = (saved.config, saved.default_model) == (profile.config, profile.default_model)
        refused = is_same and self._refuses_temperature(saved.name, value)
        return "The model did not take it, so it is not used." if refused else ""

    def _provider_rows(self, page: Page) -> None:
        name = self._draft.active_profile
        by_variable = self._origins.get(name, name) == self._in_use.active_profile
        gone = f"{quoted(name)} goes out of the list when you press Apply, and its saved key too."
        remove = page.button(
            "provider.remove",
            "Remove",
            partial(self._ask, Asked("provider", gone, "Remove it", self._remove_provider)),
            enabled=not (self._is_in_use(name) or by_variable)
            and self._draft.has_profile
            and len(self._draft.profiles) > 1,
        )
        add = page.button("provider.add", "Add", self._start_adding)
        unused = [text for text in self._file_problems if text.startswith(f"'{PROFILE_CHANGES}' is not used")]
        notes = (
            self._notes.get(("active_profile",), ""),
            self._notes.get(("profiles", name), ""),
            _wins(PROVIDER_VARIABLE) if variable(PROVIDER_VARIABLE, self._environ) else "",
            self._variable_problem,
            *(f"In the settings file, {text}." for text in unused),
        )
        options = tuple(Option(profile.name, one_line(profile.name)) for profile in self._draft.profiles)
        row = Row(
            "provider",
            Kind.CHOICE,
            "Provider",
            "" if self._is_in_use(name) else "Apply puts it in use.",
            name,
            self._base.active_profile,
            options,
            note=" ".join(filter(None, notes)),
            buttons=(add, remove),
        )
        if not self._draft.has_profile:
            row = replace(
                row,
                help="Choose one, and press Apply.",
                value="",
                saved="",
                options=(Option("", "Choose one"), *options),
                problem=_why_no_provider(self._draft),
            )
        page.add(row, self._choose_provider)
        if self._adding:
            options = (Option("", "Choose one"), *(Option(preset, preset) for preset in PRESETS))
            page.add(Row("provider.new", Kind.CHOICE, "New provider", options=options), self._add_provider)

    def _key_row(self, page: Page, profile: ProviderProfile, *, settled: bool) -> None:
        status = profile.key_status(self._environ)
        server = shown_server(server_of(profile)) or "this address"
        if status.source is not KeySource.NONE:
            text = f"{status.text}. It goes to {server}."
        elif is_cloud(profile):
            text = f"No key yet. {server} wants one."
        else:
            text = "No key. A server of your own usually needs none."
        if status.source is KeySource.VARIABLE:
            text += " While that variable is set, a saved key is not used."
        stored = status.stored and settled
        save = page.button(
            "key.save",
            "Replace key" if stored else "Save key",
            self._press_save_key,
            enabled=bool(self._key.strip()) and settled,
        )
        gone = "LM Chat takes the key out of its files now, and cannot give it back."
        remove = page.button(
            "key.remove",
            "Remove key",
            partial(self._ask, Asked("key", gone, "Remove it", self._press_remove_key)),
            enabled=stored,
        )
        waits = "Press Apply: it saves the provider, and then this key." if self._key and not settled else ""
        row = Row(
            "key",
            Kind.SECRET,
            "API key",
            f"{text} LM Chat never shows a key.",
            note=" ".join(filter(None, (status.problem, waits))),
            typed=bool(self._key),
            buttons=(save, remove),
        )
        page.add(row, self._type_key)

    def _mcp_rows(self, page: Page) -> None:
        page.heading("servers", "Servers that LM Chat uses")
        self._row(page, _SETTING["use_mcp_servers"])
        notes = {path[1]: note for path, note in self._notes.items() if path[0] == "mcp_servers"}
        running = self._running_servers()
        add_server_list(
            page, self._draft, self._base, running=running, notes=notes, open_form=self._open_form
        )
        self._waiting_rows(page, "mcp_servers")
        page.heading("open_stage", "Other AIs on the open stage")
        self._row(page, _SETTING["live_server.enabled"])
        if self._live is not None:
            add_live_status(page, self._live, self._base.live_server)
        self._row(page, _SETTING["live_server.port"])
        if self._live is not None:
            add_live_setup(page, self._live, self._ask)
        page.heading("saved_file", "Other AIs on a saved file")
        self._row(page, _SETTING["file_server.allow_writes"])
        self._row(page, _SETTING["file_server.save_on_exit"])
        named = self._store.path if self._store and variable(SETTINGS_PATH_VARIABLE, os.environ) else None
        line, lines = file_setup_lines(named)
        needs = "Needs the command lmchat-mcp, of LM Chat's Python package. Put your scene in the line."
        page.add(Row("file_setup.claude_code", Kind.COPY, "For Claude Code, in a terminal", needs, line))
        page.add(Row("file_setup.json", Kind.COPY, "For Claude Desktop, in its configuration", value=lines))

    def _form_rows(self, page: Page, form: ServerForm) -> None:
        form.add_rows(page)
        buttons = [
            page.button("server.cancel", "Cancel", self._leave_form),
            page.button("server.finish", "Done", self._finish_form),
        ]
        if form.old is not None:
            name = form.old.name
            gone = f"{quoted(name)} goes out of the settings when you press Apply."
            asked = Asked("server.done", gone, "Remove it", partial(self._remove_server, name))
            buttons.insert(0, page.button("server.remove", "Remove server", partial(self._ask, asked)))
        page.add(Row("server.done", Kind.NOTE, buttons=tuple(buttons)))

    def _file_rows(self, page: Page) -> None:
        if self._store is not None:
            help_text = "The window, the command line and the MCP servers read the same one."
            named = f"The variable {SETTINGS_PATH_VARIABLE} names it."
            note = named if variable(SETTINGS_PATH_VARIABLE, os.environ) else ""
            path = str(self._store.path)
            page.add(Row("settings_file", Kind.COPY, "Settings file", help_text, path, note=note))
        if self._file_problems:
            text = "\n".join(self._file_problems)
            page.add(Row("file_problems", Kind.NOTE, "What is wrong in that file", text, tone=Tone.BAD))
        page.add(Row("one_run", Kind.NOTE, help=ONE_RUN))


def _why_no_provider(settings: AppSettings) -> str:
    """Why the active profile of ``settings`` cannot be used."""
    try:
        settings.profile()
    except ConfigError as error:
        return f"Nothing is sent: {error}."
    return ""


def _wins(name: str) -> str:
    return f"The variable {name} is set and wins over this. A change here has no effect in this program."


def _tab_of(key: str) -> Tab:
    """The tab of the row ``key``, which is that of a setting or the name of a profile."""
    return Tab.MODEL if key == _NAME_KEY else _SETTING[key].tab


def _setting_at(path: FieldPath) -> Setting | None:
    """The setting at ``path``, which starts at ``AppSettings``. None for a whole profile or server."""
    of_profile, rest = path[0] == "profiles", path[2:] if path[0] == "profiles" else path
    return next((s for s in SETTINGS if s.of_profile == of_profile and s.path == rest), None)


def _label(path: FieldPath) -> str:
    """What the user calls what is at ``path``, in quotes."""
    setting = _setting_at(path)
    if setting is not None:
        return f'"{setting.label}"'
    return '"Provider"' if path == ("active_profile",) else quoted(path[1])
