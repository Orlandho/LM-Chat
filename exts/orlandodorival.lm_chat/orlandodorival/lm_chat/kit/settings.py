# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The settings page of the chat window (omni.ui): it draws a ``PanelState``, and passes the clicks on.

What there is to show, and what a click does, is in ``app.settings_panel``. Where things go in a window of a
certain width is in ``_settings_plan``. Both are without Kit, where pytest covers them. Here is one function
for each kind of row (``_Row``), and nothing about any single setting:

- **The page is drawn when the user opens it for the first time,** and then stays: ``kit.window`` hides it and
  shows it again. ``SettingsPage.build`` is what omni.ui calls then.
- **Widgets stay while the user types,** so that the cursor and the scroll do not jump. A new state sets the
  values of the widgets that are there. Only a row with another shape (``shape_of``) gets new widgets, and all
  of them do when there are other rows (``PanelState.layout``).
- **No widget is replaced inside its own click.** Each row, the list of rows, the tabs and the line below them
  are in a ``ui.Frame``, which builds its content again before it is drawn the next time (``rebuild``).
- **A field tells its value also when this module sets it.** That is no click of the user (``quietly``).
- **Secrets.** What is typed in a secret field is in its model, and nowhere else here. The model outlives the
  widgets, because the user can look at another tab before they save, and it is emptied as soon as
  ``PanelState.typed`` does not name it, or the user leaves. So are the texts to copy: they can have the
  token.
- Every text from outside goes through ``displayable``, and no label hides what comes after "##".
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from functools import partial
from typing import Any, cast

from omni import ui

from ..app.panel_state import Kind, PanelState, Question, Row, Tab
from ..app.settings_panel import SettingsController, SettingsView
from ._display import displayable
from ._settings_plan import (
    ARROW_WIDTH,
    GAP,
    TAB_GAP,
    TEXTS,
    TONES,
    PlacedButton,
    button_width,
    buttons_of,
    chosen,
    copy_height,
    drop_down,
    goes_to_the_top,
    identifier,
    is_a_list,
    place_buttons,
    place_tabs,
    placeholder_of,
    question_height,
    shape_of,
    texts_of,
)
from ._theme import SETTINGS_ICON
from .approval import detail_box

TITLE = "Settings"
WAITING_TITLE = "Waiting for you"
"""In the header of both pages, in place of the usual title, while a question of the chat is open."""

_MARGIN = 10
_SCROLLBAR = 12
_FIELD_HEIGHT = 26
_LINES_HEIGHT = 90
_BUTTON_HEIGHT = 26
_TICK = 20
_CARD_PADDING = 12


def _text(text: str, name: str, identifier: str = "") -> Any:  # noqa: ANN401 - omni has no stubs
    return ui.Label(
        displayable(text),
        name=name,
        word_wrap=True,
        hide_text_after_hash=False,
        height=0,
        identifier=identifier,
    )


def _tooltip(text: str) -> dict[str, str]:
    """The option of a widget for its tooltip, if there is one. Never a text that the user typed."""
    return {"tooltip": displayable(text)} if text else {}


def _model(value: str | bool) -> Any:  # noqa: ANN401 - omni has no stubs
    """The model of a field or of a tick box, with ``value``."""
    return ui.SimpleBoolModel(value) if isinstance(value, bool) else ui.SimpleStringModel(displayable(value))


def _string(model: Any) -> str:  # noqa: ANN401 - omni has no stubs
    text: str = model.get_value_as_string()
    return text


def _is_on(model: Any) -> bool:  # noqa: ANN401 - omni has no stubs
    on: bool = model.get_value_as_bool()
    return on


def _set_string(model: Any, value: str | bool) -> None:  # noqa: ANN401 - omni has no stubs
    """Only if it is another text: setting it moves the cursor, and undoes a selection."""
    text = displayable(str(value))
    if _string(model) != text:
        model.set_value(text)


def _set_on(model: Any, on: bool) -> None:  # noqa: ANN401 - omni has no stubs
    if _is_on(model) != on:
        model.set_value(on)


def _no_values(_row: Row) -> None:
    """For a row that only has texts and buttons."""


class _Row:
    """One row of the page, created in the current omni.ui container."""

    def __init__(self, row: Row, page: SettingsPage) -> None:
        self._row = row
        self._page = page
        self._shape: Hashable = None
        self._set_value: Callable[[Row], None] = _no_values
        self._releases: list[Callable[[], object]] = []  # each lets go of a callback
        self._texts: list[Any] = []
        self._buttons: dict[str, Any] = {}
        self._copied: Any = None  # the model of a text to copy
        self._scroll_to_question: float | None = None  # see ``SettingsPage.way_into_sight``
        self._frame = ui.Frame(height=0)
        with self._frame:
            self._build()

    def show(self, row: Row) -> None:
        """Show ``row``, a later state of the same one."""
        asked, self._row = self._row.question is not None, row
        if shape_of(row, self._page.room) == self._shape:
            self._show_values()
            return
        if row.question is not None and not asked:
            bottom = cast(float, self._frame.screen_position_y + self._frame.computed_height)
            height = question_height(row.question, self._page.room)
            self._scroll_to_question = self._page.way_into_sight(bottom, height)
        self._frame.set_build_fn(self._build)
        self._frame.rebuild()

    def fit(self) -> None:
        """The page has another width."""
        self.show(self._row)

    def forget(self) -> None:
        """The user leaves: a text to copy can have the token. The next state brings it back."""
        if self._copied is not None:
            self._copied.set_value("")

    def release(self) -> None:
        """Let go of the callbacks, which refer back to this object and would keep the widgets alive."""
        self._let_go()
        self._frame.destroy()

    def _let_go(self) -> None:
        for release in self._releases:
            release()
        self._releases.clear()
        self._texts.clear()
        self._buttons.clear()
        self._copied = None
        self._set_value = _no_values

    def _show_values(self) -> None:
        row = self._row
        with self._page.quietly():
            self._set_value(row)
        for label, (_style, text) in zip(self._texts, texts_of(row), strict=False):  # a title has no texts
            label.text = text
            label.visible = bool(text)
        for button in row.buttons:
            self._buttons[button.id].enabled = button.enabled

    # ------------------------------------------------------------------ what every kind has

    def _build(self) -> None:
        self._let_go()
        row = self._row
        self._shape = shape_of(row, self._page.room)
        self._placed = buttons_of(row, self._page.room)
        with ui.VStack(height=0, spacing=4):
            self._build_kind(row)
            if row.question is not None:
                self._build_question(row.question)
        self._show_values()

    def _build_kind(self, row: Row) -> None:
        match row.kind:
            case Kind.HEADING:
                self._build_heading(row)
            case Kind.NOTE:
                self._build_note(row)
            case Kind.ITEM:
                self._build_item(row)
            case Kind.SWITCH:
                self._build_switch(row)
            case Kind.CHOICE if is_a_list(row):
                self._build_options(row)
            case Kind.CHOICE:
                self._build_choice(row)
            case Kind.TEXT | Kind.NUMBER:
                self._build_text(row)
            case Kind.LINES:
                self._build_lines(row)
            case Kind.SECRET:
                self._build_secret(row)
            case Kind.COPY:
                self._build_copy(row)

    def _add_texts(self) -> None:
        self._texts = [
            _text(text, style, identifier(self._row.key, name))
            for name, (style, text) in zip(TEXTS, texts_of(self._row), strict=True)
        ]

    def _add_buttons(self, line: tuple[PlacedButton, ...]) -> None:
        for button in line:
            self._buttons[button.id] = ui.Button(
                button.text,
                width=button.width,
                height=_BUTTON_HEIGHT,
                identifier=identifier(button.id),
                clicked_fn=partial(self._page.press, button.id),
                **_tooltip("" if button.text == button.label else button.label),
            )

    def _add_buttons_beside(self) -> None:
        if self._placed.beside:
            self._add_buttons(self._placed.lines[0])

    def _add_buttons_below(self) -> None:
        if not self._placed.beside:
            for line in self._placed.lines:
                with ui.HStack(height=0, spacing=GAP):
                    self._add_buttons(line)
                    ui.Spacer()

    def _listen(self, model: Any, on_change: Callable[[], None]) -> None:  # noqa: ANN401 - omni has no stubs
        """Have the user's changes of the value ``model`` call ``on_change``."""

        def changed(_model: object) -> None:
            self._page.if_user(on_change)

        self._releases.append(partial(model.remove_value_changed_fn, model.add_value_changed_fn(changed)))

    def _edit(self, value: str | bool) -> None:
        """The user chose ``value``. The widgets then show what the row has, which can be the old one."""
        self._page.edit(self._row.key, value)
        self.show(self._row)

    # ------------------------------------------------------------------ one function for each kind

    def _build_heading(self, row: Row) -> None:
        ui.Rectangle(name="line", height=1)
        ui.Spacer(height=2)
        _text(row.label, "title")

    def _build_note(self, row: Row) -> None:
        with ui.HStack(height=0, spacing=GAP):
            with ui.VStack(height=0, spacing=2):
                if row.label:
                    _text(row.label, "row")
                self._add_texts()
            self._add_buttons_beside()
        self._add_buttons_below()

    def _build_item(self, row: Row) -> None:
        with ui.ZStack(height=0):
            ui.Rectangle(name="item")
            with ui.HStack(height=0, spacing=GAP):
                ui.Spacer(width=2)
                with ui.VStack(height=0):
                    ui.Spacer(height=6)
                    _text(row.label, "row")
                    self._add_texts()
                    ui.Spacer(height=6)
                with ui.VStack(width=0):
                    ui.Spacer(height=6)
                    with ui.HStack(height=0, spacing=GAP):
                        self._add_buttons_beside()
                    ui.Spacer()
                ui.Spacer(width=2)
        self._add_buttons_below()

    def _build_switch(self, row: Row) -> None:
        model = _model(row.value is True)
        with ui.HStack(height=0, spacing=GAP):
            ui.CheckBox(model, width=_TICK, height=_TICK, identifier=identifier(row.key))
            with ui.VStack(height=0, spacing=2):
                _text(row.label, "row")
                self._add_texts()
            self._add_buttons_beside()
        self._add_buttons_below()
        self._set_value = lambda row: _set_on(model, row.value is True)
        self._listen(model, lambda: self._edit(_is_on(model)))

    def _build_options(self, row: Row) -> None:
        """One tick for each option. A click on the one that has it leaves it there."""
        _text(row.label, "row")
        ticks: list[tuple[str, Any]] = []
        for option in row.options:
            model = _model(option.value == row.value)
            ticks.append((option.value, model))
            with ui.HStack(height=0, spacing=GAP):
                ui.CheckBox(
                    model,
                    name="option",
                    width=_TICK,
                    height=_TICK,
                    identifier=identifier(row.key, option.value),
                )
                with ui.VStack(height=0):
                    _text(option.label, "row")
                    if option.help:
                        _text(option.help, "help")
            self._listen(model, partial(self._edit, option.value))
        self._add_buttons_below()
        self._add_texts()

        def set_value(row: Row) -> None:
            for value, tick in ticks:
                _set_on(tick, value == row.value)

        self._set_value = set_value

    def _build_choice(self, row: Row) -> None:
        _text(row.label, "row")
        with ui.HStack(height=0, spacing=GAP):
            self._set_value = self._add_drop_down(row, arrow_only=False)
            self._add_buttons_beside()
        self._add_buttons_below()
        self._add_texts()

    def _build_text(self, row: Row) -> None:
        """A field, and next to it an arrow with the values that the user can take."""
        _text(row.label, "row")
        model = _model(str(row.value))
        choose = _no_values
        with ui.HStack(height=0, spacing=GAP):
            with ui.ZStack(height=_FIELD_HEIGHT):
                ui.Rectangle(name="field")
                # Behind the field, which has no background, as the hint of the prompt (``kit.window``).
                hint = ui.Label(placeholder_of(row, self._page.room), name="placeholder")
                ui.StringField(
                    model,
                    name="over",
                    enabled=row.enabled,
                    identifier=identifier(row.key),
                    **_tooltip(row.valid),
                )
            if row.options:
                choose = self._add_drop_down(row, arrow_only=True)
            self._add_buttons_beside()
        self._add_buttons_below()
        self._add_texts()

        def set_value(row: Row) -> None:
            _set_string(model, row.value)
            hint.visible = not row.value
            choose(row)

        self._set_value = set_value
        self._listen(model, lambda: self._page.edit(self._row.key, _string(model)))

    def _build_lines(self, row: Row) -> None:
        _text(row.label, "row")
        model = _model(str(row.value))
        ui.StringField(
            model,
            multiline=True,
            height=ui.Pixel(_LINES_HEIGHT),
            enabled=row.enabled,
            identifier=identifier(row.key),
        )
        self._add_buttons_below()
        self._add_texts()
        self._set_value = lambda row: _set_string(model, row.value)
        self._listen(model, lambda: self._page.edit(self._row.key, _string(model)))

    def _build_secret(self, row: Row) -> None:
        """The state never has the text. The page empties the model (``SettingsPage.secret``)."""
        _text(row.label, "row")
        model = self._page.secret(row.key)
        with ui.HStack(height=0, spacing=GAP):
            ui.StringField(
                model, password_mode=True, height=ui.Pixel(_FIELD_HEIGHT), identifier=identifier(row.key)
            )
            self._add_buttons_beside()
        self._add_buttons_below()
        self._add_texts()
        self._listen(model, lambda: self._page.edit(self._row.key, _string(model)))

    def _build_copy(self, row: Row) -> None:
        _text(row.label, "row")
        text = displayable(str(row.value))
        self._copied = model = _model(text)
        ui.StringField(
            model,
            multiline=True,
            read_only=True,
            height=ui.Pixel(copy_height(text)),
            identifier=identifier(row.key),
        )
        self._add_buttons_below()
        self._add_texts()
        self._set_value = lambda row: _set_string(model, row.value)

    def _add_drop_down(self, row: Row, *, arrow_only: bool) -> Callable[[Row], None]:
        """A drop-down list with the options of ``row``. Gives what has it show the value of a state."""
        labels, values = drop_down(row)
        width = ui.Pixel(ARROW_WIDTH) if arrow_only else ui.Fraction(1)
        combo = ui.ComboBox(
            chosen(values, row.value),
            *labels,
            arrow_only=arrow_only,
            width=width,
            height=_FIELD_HEIGHT,
            identifier=identifier(row.key, "list"),
        )
        model = cast(Any, combo.model)
        index = model.get_item_value_model()

        def on_chosen() -> None:
            number: int = index.get_value_as_int()
            value = values[number]
            if value is None:  # the item that stands for no value: back to what there is
                self.show(self._row)
            else:
                self._edit(value)

        def show_choice(row: Row) -> None:
            now = chosen(values, row.value)
            if index.get_value_as_int() != now:
                index.set_value(now)

        def changed(_model: object, _item: object) -> None:
            self._page.if_user(on_chosen)

        self._releases.append(partial(model.remove_item_changed_fn, model.add_item_changed_fn(changed)))
        return show_choice

    # ------------------------------------------------------------------ the second step

    def _build_question(self, question: Question) -> None:
        """In amber, below what the click was on: what it means, and two buttons."""
        card = cast(Any, ui.ZStack(height=0, identifier=identifier("question")))
        with card:
            ui.Rectangle(name="ask")
            with ui.VStack(height=0):
                ui.Spacer(height=_CARD_PADDING)
                with ui.HStack(height=0):
                    ui.Spacer(width=_CARD_PADDING)
                    with ui.VStack(height=0, spacing=GAP):
                        _text(f"{question.confirm.label}?", "ask_title")
                        _text(question.text, "ask")
                        if question.detail:
                            width = self._page.room - 2 * _CARD_PADDING
                            detail_box(question.detail, width, identifier("detail"))
                        with ui.HStack(height=30, spacing=GAP):
                            ui.Spacer()
                            ui.Button(
                                question.cancel.label,
                                name="deny",
                                width=button_width(question.cancel.label),
                                identifier=identifier(question.cancel.id),
                                clicked_fn=partial(self._page.press, question.cancel.id),
                            )
                            ui.Button(
                                question.confirm.label,
                                name="approve",
                                width=button_width(question.confirm.label),
                                identifier=identifier(question.confirm.id),
                                clicked_fn=partial(self._page.press, question.confirm.id),
                            )
                    ui.Spacer(width=_CARD_PADDING)
                ui.Spacer(height=_CARD_PADDING)
        ratio, self._scroll_to_question = self._scroll_to_question, None
        if ratio is not None:
            card.scroll_here_y(ratio)
            # Its texts have no height before they are drawn, so then it is higher than now.
            card.set_computed_content_size_changed_fn(partial(card.scroll_here_y, ratio))
            self._releases.append(card.destroy)


def _nothing() -> None:
    """What "Back" does once there is no window."""


class SettingsPage(SettingsView):
    """The page for ``controller``, in a window ``width`` points wide. ``on_back`` goes to the chat."""

    def __init__(self, controller: SettingsController, width: float, on_back: Callable[[], None]) -> None:
        self._controller = controller
        self._width = width
        self._on_back = on_back
        self._state = controller.state
        self._rows: dict[str, _Row] = {}
        self._rows_layout: Hashable = None  # that of the rows that are drawn
        self._secrets: dict[str, Any] = {}  # the models of the secret fields, by the key of the row
        self._is_quiet = False
        self._is_waiting = False
        self._title: Any = None  # None until ``build``
        self._waiting: Any = None
        self._tabs: Any = None
        self._scroll: Any = None
        self._body: Any = None
        self._foot: Any = None
        self._foot_shape: Hashable = None  # that of the line below the rows, as it is drawn
        self._message: Any = None
        self._foot_buttons: dict[str, Any] = {}
        controller.bind_view(self)

    # ------------------------------------------------------------------ for the window

    def open(self, tab: Tab | None = None) -> None:
        """The user goes to the settings, at ``tab`` if they asked for one."""
        if tab is not None:
            self._controller.choose_tab(tab)
        self._controller.open()

    def leave(self, *, typed_stays: bool = False) -> None:
        """The chat takes the place of the page. See ``SettingsController.leave``."""
        self._controller.leave(typed_stays=typed_stays)
        if not typed_stays:
            self._empty_secrets(())
        for row in self._rows.values():
            row.forget()

    def show_waiting(self, waiting: bool) -> None:
        """Say in the header that a question of the chat waits, or stop saying it."""
        self._is_waiting = waiting
        if self._title is not None:
            self._waiting.visible = waiting
            self._title.visible = not waiting

    def set_width(self, width: float) -> None:
        """Fit the page in ``width``."""
        lines = place_tabs(self._width - 2 * _MARGIN)
        self._width = width
        if self._body is None:
            return
        if place_tabs(width - 2 * _MARGIN) != lines:
            self._tabs.rebuild()
        for row in self._rows.values():
            row.fit()

    def destroy(self) -> None:
        """Let go of the callbacks, which refer back to this object and would keep the window alive."""
        self._controller.bind_view(None)
        self._release_rows()
        self._empty_secrets(())
        self._secrets.clear()
        for frame in (self._tabs, self._body, self._foot):
            if frame is not None:
                frame.destroy()
        self._foot_buttons.clear()
        self._title = self._waiting = self._tabs = self._scroll = None
        self._body = self._foot = self._message = None
        self._on_back = _nothing

    # ------------------------------------------------------------------ SettingsView

    def show_settings(self, state: PanelState) -> None:
        """See ``SettingsView.show_settings``."""
        before, self._state = self._state, state
        self._empty_secrets(state.typed)
        if self._body is None:
            return
        self._title.text = f"{TITLE}: {state.tab.value}"
        if state.tab is not before.tab:
            self._tabs.rebuild()
        if state.layout != self._rows_layout:
            if goes_to_the_top(before, state):
                self._scroll.scroll_y = 0
            self._body.rebuild()
        else:
            for row in state.rows:
                self._rows[row.key].show(row)
        if self._shape_of_foot() == self._foot_shape:
            self._show_foot()
        else:
            self._foot.rebuild()

    # ------------------------------------------------------------------ for the rows

    @property
    def room(self) -> float:
        """How wide a row is."""
        return self._width - 2 * _MARGIN - _SCROLLBAR

    def way_into_sight(self, top: float, height: float) -> float | None:
        """Where ``scroll_here_y`` has to bring what begins at ``top`` on the screen. None: it is in sight.

        Its end goes to the end of what can be seen, or its start to the start if there is no room for all of
        it: then the user reads before they get to the buttons.
        """
        room = cast(float, self._scroll.computed_height)
        if top + height <= self._scroll.screen_position_y + room:
            return None
        return 1.0 if height <= room else 0.0

    def edit(self, key: str, value: str | bool) -> None:
        """The user typed or chose ``value`` in the row ``key``."""
        self._controller.edit(key, value)

    def press(self, button: str) -> None:
        """The user pressed the button with this id."""
        self._controller.press(button)

    def if_user(self, on_change: Callable[[], None]) -> None:
        """Call ``on_change``, unless it was this module that changed the value."""
        if not self._is_quiet:
            on_change()

    @contextmanager
    def quietly(self) -> Generator[None]:
        """What changes in here is no click of the user."""
        before, self._is_quiet = self._is_quiet, True
        try:
            yield
        finally:
            self._is_quiet = before

    def secret(self, key: str) -> Any:  # noqa: ANN401 - omni has no stubs
        """The model of the secret field of the row ``key``, with what is typed and not saved."""
        if key not in self._secrets:
            self._secrets[key] = _model("")
        return self._secrets[key]

    def _empty_secrets(self, typed: tuple[str, ...]) -> None:
        """Empty every secret field but those of the rows ``typed``."""
        with self.quietly():
            for key, model in self._secrets.items():
                if key not in typed:
                    _set_string(model, "")

    # ------------------------------------------------------------------ drawing

    def build(self) -> None:
        """Draw the page in the current omni.ui container."""
        with ui.VStack(identifier=identifier("page")):
            self._build_header()
            self._tabs = ui.Frame(height=0, build_fn=self._build_tabs)
            self._scroll = ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                identifier=identifier("scroll"),
            )
            with self._scroll, ui.HStack(height=0):
                ui.Spacer(width=_MARGIN)
                self._body = ui.Frame(height=0, build_fn=self._build_rows)
                ui.Spacer(width=_MARGIN)
            self._foot = ui.Frame(height=0, build_fn=self._build_foot)

    def _build_header(self) -> None:
        with ui.ZStack(height=40):
            ui.Rectangle(name="bar")
            with ui.HStack(spacing=4):
                ui.Spacer(width=_MARGIN - 4)
                ui.Button(
                    "< Back",
                    name="bar",
                    width=button_width("< Back"),
                    tooltip="Back to the chat",
                    identifier=identifier("back"),
                    clicked_fn=self._on_back,
                )
                self._title = ui.Label(
                    f"{TITLE}: {self._state.tab.value}",
                    name="title",
                    visible=not self._is_waiting,
                    identifier=identifier("title"),
                )
                self._waiting = ui.Label(
                    WAITING_TITLE, name="waiting", visible=self._is_waiting, identifier=identifier("waiting")
                )
                ui.Button(
                    "",
                    name="bar",
                    width=34,
                    image_url=SETTINGS_ICON,
                    image_width=18,
                    image_height=18,
                    tooltip="Back to the chat",
                    identifier=identifier("close"),
                    clicked_fn=self._on_back,
                )

    def _build_tabs(self) -> None:
        with ui.ZStack(height=0):
            ui.Rectangle(name="bar")
            with ui.VStack(height=0, spacing=TAB_GAP):
                for line in place_tabs(self._width - 2 * _MARGIN):
                    with ui.HStack(height=0, spacing=TAB_GAP):
                        ui.Spacer(width=_MARGIN - TAB_GAP)
                        for tab in line:
                            ui.Button(
                                tab.value,
                                name="tab_open" if tab is self._state.tab else "tab",
                                width=button_width(tab.value),
                                height=28,
                                identifier=identifier("tab", tab.value),
                                clicked_fn=partial(self._controller.choose_tab, tab),
                            )
                        ui.Spacer()
                ui.Spacer(height=4)

    def _build_rows(self) -> None:
        self._release_rows()
        state = self._state
        self._rows_layout = state.layout
        with ui.VStack(height=0, spacing=12):
            ui.Spacer(height=0)
            for row in state.rows:
                self._rows[row.key] = _Row(row, self)
            ui.Spacer(height=0)

    def _release_rows(self) -> None:
        for row in self._rows.values():
            row.release()
        self._rows.clear()

    def _build_foot(self) -> None:
        """What happened, or what Apply is for, and the buttons that are always in sight, Apply the last."""
        state = self._state
        placed = place_buttons(state.buttons, self._width - 2 * _MARGIN)
        buttons = [button for line in placed.lines for button in line]
        self._foot_shape = self._shape_of_foot()
        self._foot_buttons.clear()
        with ui.ZStack(height=0):
            ui.Rectangle(name="bar")
            with ui.VStack(height=0):
                ui.Spacer(height=GAP)
                with ui.HStack(height=0, spacing=GAP):
                    ui.Spacer(width=_MARGIN - GAP)
                    self._message = _text(state.message, TONES[state.tone], identifier("message"))
                    for button in buttons:
                        is_last = button is buttons[-1]
                        self._foot_buttons[button.id] = ui.Button(
                            button.text,
                            name="send" if is_last else "",
                            width=button.width,
                            height=30,
                            identifier=identifier(button.id),
                            clicked_fn=partial(self.press, button.id),
                        )
                    ui.Spacer(width=_MARGIN - GAP)
                ui.Spacer(height=GAP)
        self._show_foot()

    def _shape_of_foot(self) -> Hashable:
        return self._state.tone, tuple((button.id, button.label) for button in self._state.buttons)

    def _show_foot(self) -> None:
        self._message.text = displayable(self._state.message)
        for button in self._state.buttons:
            self._foot_buttons[button.id].enabled = button.enabled
