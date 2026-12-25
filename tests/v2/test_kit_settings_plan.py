# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._settings_plan``: where things go on the settings page. It imports no Kit, so pytest can run it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app._panel_settings import SETTINGS
from orlandodorival.lm_chat.app.panel_state import (
    Button,
    Kind,
    Option,
    PanelState,
    Question,
    Row,
    Tab,
    Tone,
)
from orlandodorival.lm_chat.kit._settings_plan import (
    ARROW_WIDTH,
    GAP,
    TAB_GAP,
    TONES,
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
    question_of,
    shape_of,
    texts_of,
)

from .app.panel_support import Panel
from .package_scan import PACKAGE_DIR

NARROW = 320 - 32.0  # a row in the narrowest window: without the margins and the scroll bar
WIDE = 480 - 32.0
HOST = "models.a-very-long-name-of-a-server.example.com:1234"
SAVE, REMOVE = Button("key.save", "Save key"), Button("key.remove", "Remove key")
QUESTION = Question("It can do anything.", "", Button("cancel", "Cancel"), Button("confirm", "Turn it on"))


def test_the_tabs_take_a_second_line_only_in_a_narrow_window() -> None:
    assert place_tabs(480 - 20) == (tuple(Tab),)
    lines = place_tabs(320 - 20)
    assert len(lines) == 2
    assert [tab for line in lines for tab in line] == list(Tab)
    for width in (0, 100, 200, 300, 400):
        for line in place_tabs(width):
            together = sum(button_width(tab.value) for tab in line) + TAB_GAP * (len(line) - 1)
            assert together <= width or len(line) == 1


def test_buttons_go_next_to_a_field_only_if_the_field_keeps_one_half() -> None:
    wide, narrow = place_buttons((SAVE, REMOVE), WIDE), place_buttons((SAVE, REMOVE), NARROW)
    assert (wide.beside, [len(line) for line in wide.lines]) == (True, [2])
    assert (narrow.beside, [len(line) for line in narrow.lines]) == (False, [2])
    assert place_buttons((), WIDE).lines == ()
    assert not place_buttons((SAVE,), WIDE, has_text=False).beside  # there is nothing to be next to


def test_buttons_that_do_not_fit_on_one_line_take_more() -> None:
    many = [Button(str(number), "Some words") for number in range(7)]
    lines = place_buttons(many, NARROW).lines
    assert [button.id for line in lines for button in line] == [button.id for button in many]
    assert max(len(line) for line in lines) == 3
    for line in lines:
        assert sum(button.width for button in line) + GAP * (len(line) - 1) <= NARROW


def test_a_button_with_a_long_host_keeps_its_end_which_says_whose_it_is() -> None:
    ((button,),) = place_buttons((Button("check.find", f"Find models on {HOST}"),), NARROW).lines
    assert button.text.startswith("Find models")
    assert button.text.endswith("example.com:1234")
    assert "..." in button.text
    assert button.label == f"Find models on {HOST}"
    assert button.width <= NARROW


@pytest.mark.parametrize(
    ("row", "beside"),
    [
        (Row("a", Kind.SECRET, buttons=(SAVE,)), True),
        (Row("a", Kind.NOTE, help="Not tested yet.", buttons=(SAVE,)), True),
        (Row("a", Kind.NOTE, buttons=(SAVE,)), False),
        (Row("a", Kind.LINES, buttons=(SAVE,)), False),
        (Row("a", Kind.COPY, buttons=(SAVE,)), False),
        (Row("a", Kind.CHOICE, options=(Option("x", "X", "Why"),), buttons=(SAVE,)), False),
        (Row("a", Kind.CHOICE, options=(Option("x", "X"),), buttons=(SAVE,)), True),
    ],
)
def test_where_the_buttons_of_each_kind_of_row_go(row: Row, beside: bool) -> None:
    assert buttons_of(row, WIDE).beside is beside


def test_what_an_empty_field_says_fits_in_the_field() -> None:
    row = Row("a", Kind.TEXT, placeholder="The first one that the server lists")
    assert placeholder_of(row, WIDE) == row.placeholder
    short = placeholder_of(replace(row, buttons=(SAVE, REMOVE), options=(Option("x", "X"),)), WIDE)
    room = WIDE - button_width("Save key") - button_width("Remove key") - ARROW_WIDTH - 3 * GAP
    assert short.endswith("...")
    assert button_width(short) <= room


def test_typing_in_a_row_changes_no_shape() -> None:
    """The widgets of a row stay while its shape is the same, and with them the cursor."""
    for kind in (Kind.TEXT, Kind.NUMBER, Kind.LINES, Kind.SECRET):
        row = Row("a", kind, "A", value="1", options=(Option("1", "One"),), buttons=(SAVE,))
        typed = replace(
            row,
            value="x",
            typed=True,
            problem="It must be a number.",
            note="The variable X wins.",
            buttons=(replace(SAVE, enabled=False),),
        )
        assert shape_of(typed, WIDE) == shape_of(row, WIDE)


@pytest.mark.parametrize(
    "change",
    [
        {"question": QUESTION},
        {"options": (Option("a", "A"),)},
        {"buttons": (REMOVE,)},
        {"buttons": (Button("key.save", "Replace key"),)},
        {"tone": Tone.BAD},
        {"enabled": False},
    ],
)
def test_what_needs_other_widgets_changes_the_shape(change: dict[str, object]) -> None:
    row = Row("a", Kind.TEXT, value="a", buttons=(SAVE,))
    changed = replace(row, **change)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert shape_of(changed, WIDE) != shape_of(row, WIDE)


def test_another_width_changes_the_shape_only_if_a_button_moves() -> None:
    row = Row("a", Kind.SECRET, buttons=(SAVE, REMOVE))
    assert shape_of(row, WIDE) == shape_of(row, WIDE - 40) != shape_of(row, NARROW)


def test_no_key_that_is_typed_changes_the_shape_of_a_row_that_has_the_cursor(tmp_path: Path) -> None:
    """With the rows of the real panel: the row in which the user types stays as it is."""
    panel = Panel(tmp_path)
    for tab in Tab:
        rows = panel.go(tab).state.rows
        for row in rows:
            if row.kind not in (Kind.TEXT, Kind.NUMBER, Kind.SECRET):
                continue
            before = shape_of(row, WIDE)
            for typed in ("7", "7x", "7x y", ""):
                panel.controller.edit(row.key, typed)
                assert shape_of(panel.row(row.key), WIDE) == before, row.key
            panel.controller.press("discard")


def test_the_texts_below_a_row_are_always_as_many_and_the_risk_is_there_once() -> None:
    row = Row("a", Kind.SWITCH, help="It asks.", problem="No.", note="Wins \ud83d", risk="Anything.")
    assert texts_of(row) == (
        ("error", "No."),
        ("help", "It asks."),
        ("risk", "Anything."),
        ("note", "Wins \\ud83d"),
    )
    asked = texts_of(replace(row, question=QUESTION, tone=Tone.GOOD))
    assert [style for style, _text in asked] == ["error", "good", "risk", "note"]
    assert dict(asked)["risk"] == ""  # the question says it
    assert len(texts_of(Row("a", Kind.TEXT))) == 4
    assert set(TONES) == set(Tone)


def test_a_drop_down_list_has_an_item_for_what_is_not_in_it() -> None:
    options = (Option("a", "Model ## a"), Option("", "The first \ud83d\n one"))
    typed = Row("model", Kind.TEXT, value="b", options=options)
    labels, values = drop_down(typed)
    assert labels == ("Choose one", "Model # # a", "The first \\ud83d one")
    assert values == (None, "a", "")
    assert [chosen(values, value) for value in ("b", "a", "")] == [0, 1, 2]

    choice = Row("kind", Kind.CHOICE, value="a", options=options)
    assert drop_down(choice)[1] == ("a", "")
    gone = replace(choice, value="z")
    assert drop_down(gone)[1] == (None, "a", "")
    assert shape_of(gone, WIDE) != shape_of(choice, WIDE)


def test_options_with_an_explanation_are_a_list(tmp_path: Path) -> None:
    rows = Panel(tmp_path).go(Tab.PERMISSIONS).rows
    assert is_a_list(rows["stage_changes"])
    assert not is_a_list(rows["approval_without_window"])


def test_a_text_to_copy_is_as_high_as_its_lines_up_to_a_limit() -> None:
    assert copy_height("one") < copy_height("one\ntwo") < copy_height("x\n" * 7) == copy_height("x\n" * 70)


def test_a_question_is_known_by_its_row_and_by_what_it_says() -> None:
    """The page scrolls to one that is new, and only then."""

    def state(*rows: Row) -> PanelState:
        return PanelState(Tab.MCP, rows, "", Tone.PLAIN, ())

    row, other = Row("a", Kind.NOTE), Row("b", Kind.NOTE)
    asks = replace(row, question=QUESTION)
    assert question_of(state()) is question_of(state(row, other)) is None
    assert question_of(state(other, asks)) == question_of(state(asks)) == ("a", QUESTION)
    assert question_of(state(replace(other, question=QUESTION))) != question_of(state(asks))
    assert question_of(state(replace(row, question=replace(QUESTION, detail="npx")))) != ("a", QUESTION)


def test_an_identifier_has_no_character_that_ends_a_search_for_it() -> None:
    assert identifier("budgets.max_tool_rounds") == "lm_chat_settings_budgets_max_tool_rounds"
    assert identifier("server:a 'b' \ud83d/é:0", "list") == "lm_chat_settings_server_a__b______0_list"


def test_another_page_starts_at_its_top_and_one_with_a_new_row_does_not() -> None:
    def state(tab: Tab, *keys: str) -> PanelState:
        return PanelState(tab, tuple(Row(key, Kind.NOTE) for key in keys), "", Tone.PLAIN, ())

    before = state(Tab.MCP, "servers", "a")
    assert not goes_to_the_top(before, state(Tab.MCP, "servers", "a", "b"))
    assert goes_to_the_top(before, state(Tab.MCP, "server"))  # the form of one server
    assert goes_to_the_top(before, state(Tab.LIMITS, "servers"))
    assert goes_to_the_top(before, state(Tab.MCP))


def test_the_page_has_nothing_about_any_single_setting() -> None:
    """A new setting is one more entry in ``app._panel_settings``, and is drawn as the others of its kind."""
    drawing = "".join(
        (PACKAGE_DIR / "kit" / name).read_text(encoding="utf-8")
        for name in ("settings.py", "_settings_plan.py")
    )
    for setting in SETTINGS:
        assert f'"{setting.key}"' not in drawing
        assert setting.label not in drawing or setting.label == "Model"  # it is a tab too
