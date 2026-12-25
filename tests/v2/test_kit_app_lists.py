# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._app_lists``: read what the lists of Omniverse give. It imports no Kit."""

from __future__ import annotations

import inspect
from typing import Any, Optional

import pytest

from orlandodorival.lm_chat.domain import JsonValue
from orlandodorival.lm_chat.kit._app_lists import (
    as_json,
    command_name,
    first_paragraph,
    parameter_texts,
    parameters_fault,
    same_value,
    setting_paths,
    signature_of,
)


class MoveCommand:
    """Move it.

    Args:
        path: which one
    """

    def __init__(self, path: str, to: Any, by: Optional[list[float]] = None, *, fast: bool = False) -> None:  # noqa: ANN401, UP045
        pass


class Anything:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass


class Command:
    pass


def test_the_parameters_of_a_command_read_as_in_its_source() -> None:
    texts = parameter_texts(signature_of(MoveCommand))
    assert texts[0] == "path: str"
    assert texts[1] == "to: Any"
    assert texts[2].startswith("by: ")
    assert texts[2].endswith(" = None")
    assert texts[3] == "fast: bool = False"


def test_what_takes_anything_says_nothing() -> None:
    assert parameter_texts(signature_of(Anything)) == ()
    assert parameters_fault(signature_of(Anything), {"a": 1}) == ""


def test_an_action_can_have_other_parameters_than_python_ones() -> None:
    assert parameter_texts({"path": "a string"}) == ("path",)
    assert parameters_fault({"path": "a string"}, {"other": 1}) == ""


def _function(a: int, b: int = 2) -> None:
    del a, b


@pytest.mark.parametrize(
    ("given", "fault"),
    [
        ({"a": 1}, ""),
        ({"a": 1, "b": 3}, ""),
        ({}, "missing a required argument: 'a'"),
        ({"a": 1, "c": 3}, "got an unexpected keyword argument 'c'"),
    ],
)
def test_parameters_that_do_not_fit(given: dict[str, object], fault: str) -> None:
    assert parameters_fault(inspect.signature(_function).parameters, given) == fault


def test_a_command_that_does_not_tell() -> None:
    assert dict(signature_of(type("Odd", (), {"__signature__": 3}))) == {}


def test_the_name_of_a_command() -> None:
    assert command_name(MoveCommand) == "Move"
    assert command_name(Anything) == "Anything"
    assert command_name(Command) == "Command"


def test_the_first_paragraph() -> None:
    assert first_paragraph(MoveCommand.__doc__) == "Move it."
    assert first_paragraph("\n  One\n  line.\n\n  Two.") == "One line."
    assert first_paragraph(None) == ""


def test_the_paths_of_the_settings() -> None:
    tree = {
        "rtx": {"rendermode": "PathTracing", "post": {"on": True, "color": [1.0, 2.0]}, "none": {}},
        "rtx-defaults": {"rendermode": "PathTracing"},
        "rtx-transient": {"x": None},
    }
    assert list(setting_paths(tree)) == [
        "/rtx/rendermode",
        "/rtx/post/on",
        "/rtx/post/color",
        "/rtx-transient/x",
    ]


def test_a_tree_without_an_end_ends() -> None:
    tree: dict[str, object] = {}
    tree["again"] = tree
    assert list(setting_paths(tree)) == []


@pytest.mark.parametrize(
    ("value", "json"),
    [
        (None, None),
        (True, True),
        ((1, 2.5), [1, 2.5]),
        ({"a": ("b",), 3: None}, {"a": ["b"], "3": None}),
        (MoveCommand, str(MoveCommand)),
    ],
)
def test_as_json(value: object, json: JsonValue) -> None:
    assert as_json(value) == json


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        (0.1, 0.10000000149, True),
        (0.1, 0.2, False),
        ([0.1, 1], [0.10000000149, 1.0], True),
        ([1], [1, 2], False),
        ("a", "a", True),
        ("1", 1, False),
        (None, 0, False),
    ],
)
def test_same_value(one: JsonValue, other: JsonValue, same: bool) -> None:
    assert same_value(one, other) is same
