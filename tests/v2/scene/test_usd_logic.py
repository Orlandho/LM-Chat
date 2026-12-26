# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The logic that a scene keeps: reactions, which run without a question, and programs (LMCHAT-143).

A scene can come from anybody, so what a reaction may change is checked when it is written and when the scene
plays. The second half of these tests writes the reactions by hand, as a hostile file would have them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import (
    Animate,
    AttrValue,
    PhysicsBody,
    React,
    SetPhysics,
    SetScript,
)

from .conftest import UsdApi
from .motion_helpers import Prim, Stage, author, layer_texts, value

DOOR, BALL = "/World/Door", "/World/Ball"
PROGRAM = "def update(time, dt):\n    pass\n"


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """A door and a ball."""
    stage = usd.Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(usd.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    usd.UsdGeom.Cube.Define(stage, DOOR)
    usd.UsdGeom.Sphere.Define(stage, BALL)
    return stage


def plan(usd: UsdApi, stage: Stage, op: React | SetScript) -> object:
    return usd.motion.plan_motion(stage, op)


def found(usd: UsdApi, stage: Stage) -> tuple[list[Any], list[str]]:
    """The reactions of the scene, and why the others cannot run."""
    return usd.logic.reactions_in(stage)


# ------------------------------------------------------------------------------------ React


@pytest.mark.parametrize(
    ("name", "given", "kept"),
    [
        ("translate", (0, 3, 0), (0, 3, 0)),
        ("rotate_xyz_deg", (0, 90, 0), (0, 90, 0)),
        ("scale", (1, 2, 1), (1, 2, 1)),
        ("size", 4, 4),
        ("visibility", "invisible", "invisible"),
        ("primvars:displayColor", (0, 1, 0), [(0, 1, 0)]),
        ("mine", True, True),
    ],
)
def test_a_reaction_is_read_as_it_was_written(
    usd: UsdApi, stage: Stage, name: str, given: AttrValue, kept: object
) -> None:
    stage.GetPrimAtPath(DOOR).CreateAttribute("mine", usd.Sdf.ValueTypeNames.Bool)
    written = author(usd, stage, React(DOOR, BALL, 2.5, name, given, seconds=0.5))
    assert written.created == f"{DOOR}/React_{name.replace(':', '_')}"
    (reaction,), faults = found(usd, stage)
    assert faults == []
    near = reaction.trigger
    assert (reaction.name, near.distance, reaction.seconds) == (name, 2.5, 0.5)
    assert reaction.value == type(reaction.value)(kept)
    assert [str(prim.GetPath()) for prim in (reaction.target, near.watch, near.near)] == [
        DOOR,
        BALL,
        DOOR,
    ]


def test_another_reaction_for_the_same_name_takes_its_place(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, React(DOOR, BALL, 2, "size", 4, near="/World"), React(DOOR, BALL, 9, "size", 8))
    author(usd, stage, React(DOOR, BALL, 1, "translate", (0, 1, 0)))
    reactions, _ = found(usd, stage)
    assert [(one.name, one.trigger.distance, str(one.trigger.near.GetPath())) for one in reactions] == [
        ("size", 9, DOOR),
        ("translate", 1, DOOR),
    ]


def test_a_reaction_follows_what_it_points_to_into_a_scene_that_references_it(
    usd: UsdApi, stage: Stage
) -> None:
    author(usd, stage, React(DOOR, BALL, 2, "size", 4))
    house = usd.Usd.Stage.CreateInMemory()
    house.DefinePrim("/House/Hall", "Xform").GetReferences().AddReference(stage.GetRootLayer().identifier)
    (reaction,), _ = found(usd, house)
    assert str(reaction.trigger.watch.GetPath()) == "/House/Hall/Ball"


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (React("/World", BALL, 1, "translate", (0, 1, 0)), "/World/Ball is part of /World, so it is always"),
        (React(DOOR, "/World/Looks", 1, "size", 1), "/World/Looks is not an object with a place"),
        (React(DOOR, BALL, 1, "size", 1, near="/World/Looks"), "/World/Looks is not an object with a place"),
        (React("/World/Looks", BALL, 1, "mine", 1), "/World/Looks has no place in the scene: say in near"),
        (React(DOOR, BALL, 1, "nothing", 1), "attribute not found: /World/Door.nothing"),
        (React(DOOR, BALL, 1, "size", "big"), "expected a double value, got str"),
        (React(DOOR, BALL, 1, "visibility", "gone"), "'gone' is not an allowed token"),
        (React(DOOR, BALL, 1, "translate", 1), "translate takes 3 numbers"),
        (
            React(DOOR, BALL, 1, "xformOp:translate", (0, 1, 0)),
            "to move an object, use translate",
        ),
        (React("/World/Body", BALL, 1, "scale", (1, 2, 1)), "/World/Body is a dynamic body"),
        (
            React("/World/Shelf", BALL, 1, "translate", (1, 2, 1)),
            "/World/Shelf/Cup, inside /World/Shelf",
        ),
        (
            React("/World/Taken", BALL, 1, "size", 1),
            "already exists at /World/Taken/React_size",
        ),
    ],
)
def test_what_cannot_react_says_why(usd: UsdApi, stage: Stage, op: React, reason: str) -> None:
    stage.DefinePrim("/World/Looks", "Scope")
    stage.DefinePrim("/World/Taken/React_size", "Scope")
    stage.DefinePrim("/World/Taken", "Cube")
    stage.DefinePrim("/World/Shelf", "Xform")
    for path in ("/World/Body", "/World/Shelf/Cup"):
        stage.DefinePrim(path, "Cube")
        author(usd, stage, SetPhysics(path, PhysicsBody.DYNAMIC))
    with pytest.raises(ValueError, match=reason):
        plan(usd, stage, op)


def test_an_object_can_react_to_its_own_place(usd: UsdApi, stage: Stage) -> None:
    """The ball grows when it comes near the door."""
    author(usd, stage, React(BALL, BALL, 1, "radius", 2, near=DOOR))
    (reaction,), _ = found(usd, stage)
    assert reaction.trigger.watch == reaction.target != reaction.trigger.near


def test_what_is_inside_an_instance_can_be_watched_and_not_changed(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube.Define(stage, "/Robot/Hand")
    copy = usd.UsdGeom.Xform.Define(stage, "/World/Copy").GetPrim()
    copy.GetReferences().AddInternalReference("/Robot")
    copy.SetInstanceable(True)
    author(usd, stage, React(DOOR, "/World/Copy/Hand", 1, "size", 3))
    (reaction,), faults = found(usd, stage)
    assert (str(reaction.trigger.watch.GetPath()), faults) == ("/World/Copy/Hand", [])
    with pytest.raises(ValueError, match="/World/Copy/Hand is inside an instance"):
        plan(usd, stage, React("/World/Copy/Hand", BALL, 1, "size", 3))


def test_a_key_a_click_and_another_reaction_are_triggers_too(usd: UsdApi, stage: Stage) -> None:
    author(
        usd,
        stage,
        React(DOOR, None, None, "translate", (0, 3, 0), key="E"),
        React(BALL, None, None, "radius", 2, click=DOOR),
        React("/World", None, None, "visibility", "invisible", follow=DOOR),
    )
    reactions, faults = found(usd, stage)
    assert faults == []
    triggers = {str(one.target.GetPath()): one.trigger for one in reactions}
    door = stage.GetPrimAtPath(DOOR)
    logic = usd.logic
    assert triggers == {DOOR: logic.Key("E"), BALL: logic.Click(door), "/World": logic.Follow(door)}
    said = {usd.motion.motion_of(one.prim)[0].partition(", ")[0] for one in reactions}
    assert said == {
        "reaction: each time the user presses E",
        f"reaction: each time the user clicks {DOOR}",
        f"reaction: while the reaction of {DOOR} is on",
    }


def test_another_trigger_leaves_nothing_of_the_one_before(usd: UsdApi, stage: Stage) -> None:
    first = author(usd, stage, React(DOOR, BALL, 2, "size", 4, near="/World"))
    second = author(usd, stage, React(DOOR, None, None, "size", 4, key="E"))
    (reaction,), _ = found(usd, stage)
    assert reaction.trigger == usd.logic.Key("E")
    assert (first.created, second.created) == (f"{DOOR}/React_size", None)  # the second one is not new
    assert not reaction.prim.HasRelationship("lmchat:watch")
    assert not reaction.prim.HasAttribute("lmchat:distance")


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (React(BALL, None, None, "radius", 2, follow=DOOR), f"{DOOR} has no reaction that {BALL} could"),
        (React(BALL, None, None, "radius", 2, click="/World/Looks"), "/World/Looks is not an object with a"),
    ],
)
def test_a_trigger_that_can_never_happen_is_refused(
    usd: UsdApi, stage: Stage, op: React, reason: str
) -> None:
    stage.DefinePrim("/World/Looks", "Scope")
    with pytest.raises(ValueError, match=reason):
        plan(usd, stage, op)


# ------------------------------------------------------------------------------------ a hostile file


def by_hand(
    usd: UsdApi, target: Prim, name: str, kind: str, held: object, *, types: dict[str, str] | None = None
) -> str:
    """Write a reaction into the scene without LM Chat, and return its path.

    ``types`` are other types for some of its parts, with the empty value of that type, or "" for none.
    """
    path = target.GetPath().AppendChild("Bad")
    prim = target.GetStage().DefinePrim(path, "Scope")
    parts: dict[str, tuple[str, object]] = {
        "logic": ("Token", "reaction"),
        "name": ("String", name),
        "value": (kind, held),
        "distance": ("Double", 5.0),
        "seconds": ("Double", 1.0),
    }
    for part, (usual, given) in parts.items():
        type_name = usual if types is None else types.get(part, usual)
        if not type_name:
            continue
        value_type = getattr(usd.Sdf.ValueTypeNames, type_name)
        attribute = prim.CreateAttribute(f"lmchat:{part}", value_type)
        if type_name != usual:
            attribute.Set(value_type.defaultValue)
        elif given is not None:
            attribute.Set(given)
    prim.CreateRelationship("lmchat:watch").SetTargets([BALL])
    return str(path)


def refusal(usd: UsdApi, stage: Stage, path: str) -> str:
    """Why the only reaction of the scene does not run. ``describe_prim`` says the same."""
    reactions, faults = found(usd, stage)
    assert reactions == []
    (fault,) = faults
    reason = fault.removeprefix(f"{path}: ")
    assert reason != fault
    lines = usd.motion.motion_of(stage.GetPrimAtPath(path))
    assert lines == (f"reaction: it cannot run, {reason}",)
    return reason


@pytest.mark.parametrize(
    ("kind", "name", "held"),
    [
        ("Asset", "inputs:file", "//server/share/a.png"),
        ("String", "inputs:script", "import os"),
        ("Token", "inputs:kind", "anything"),
        ("TokenArray", "inputs:kinds", ["anything"]),
        ("StringArray", "inputs:texts", ["import os"]),
        ("AssetArray", "inputs:files", []),
    ],
)
def test_a_file_cannot_make_a_reaction_change_a_text_or_a_path(
    usd: UsdApi, stage: Stage, kind: str, name: str, held: object
) -> None:
    door = stage.GetPrimAtPath(DOOR)
    door.CreateAttribute(name, getattr(usd.Sdf.ValueTypeNames, kind))
    held = usd.Sdf.AssetPath(held) if kind == "Asset" else held
    path = by_hand(usd, door, name, kind, held)
    assert "a reaction can change numbers, true or false, and visibility" in refusal(usd, stage, path)
    with pytest.raises(ValueError, match="a reaction can change numbers"):
        plan(usd, stage, React(DOOR, BALL, 1, name, "x"))


def test_the_tokens_that_a_file_allows_do_not_count(usd: UsdApi, stage: Stage) -> None:
    """``allowedTokens`` can be written into the scene, also over those of a schema."""
    door = stage.GetPrimAtPath(DOOR)
    mine = door.CreateAttribute("inputs:kind", usd.Sdf.ValueTypeNames.Token)
    mine.SetMetadata("allowedTokens", ["anything"])
    path = by_hand(usd, door, "inputs:kind", "Token", "anything")
    assert "a reaction can change numbers, true or false, and visibility" in refusal(usd, stage, path)
    door.GetAttribute("visibility").SetMetadata("allowedTokens", ["anything"])
    by_hand(usd, door, "visibility", "Token", "anything")
    assert refusal(usd, stage, path) == "/World/Door.visibility does not take 'anything'"
    by_hand(usd, door, "visibility", "Token", "invisible")
    assert len(found(usd, stage)[0]) == 1


@pytest.mark.parametrize("kind", ["OmniGraphNode", "OmniGraph"])
def test_a_part_of_a_graph_cannot_react(usd: UsdApi, stage: Stage, kind: str) -> None:
    node = stage.DefinePrim("/World/Graph", kind)
    node.CreateAttribute("inputs:number", usd.Sdf.ValueTypeNames.Double)
    path = by_hand(usd, node, "inputs:number", "Double", 1.0)
    reason = "/World/Graph is a part of a graph, and a reaction cannot change one"
    assert refusal(usd, stage, path) == reason
    with pytest.raises(ValueError, match=reason):
        plan(usd, stage, React("/World/Graph", BALL, 1, "inputs:number", 1, near=DOOR))


@pytest.mark.parametrize(
    ("name", "kind", "held", "reason"),
    [
        ("purpose", "Token", "guide", "/World/Door.purpose is a token"),  # uniform
        ("doubleSided", "Bool", True, "/World/Door.doubleSided is a bool"),  # uniform
        ("xformOpOrder", "TokenArray", [], "to move an object, use translate"),
        ("xformOp:translate", "Double3", (0, 1, 0), "to move an object, use translate"),
        ("material:binding", "String", "/World/Looks", "attribute not found: /World/Door.material:binding"),
        ("nothing", "Double", 1.0, "attribute not found: /World/Door.nothing"),
        ("", "Double", 1.0, "attribute not found: /World/Door."),
        ("a b", "Double", 1.0, "attribute not found: /World/Door.a b"),
        ("size", "Float", 1.0, "its value is not a double, as /World/Door.size is"),
        ("size", "Double", None, "it is not complete"),
        ("translate", "Float3", (0, 1, 0), "its value is not a double3, as /World/Door.translate is"),
    ],
)
def test_a_reaction_written_by_hand_is_checked_again(  # noqa: PLR0917 - one for each column
    usd: UsdApi, stage: Stage, name: str, kind: str, held: object, reason: str
) -> None:
    door = stage.GetPrimAtPath(DOOR)
    door.CreateRelationship("material:binding").SetTargets([BALL])
    path = by_hand(usd, door, name, kind, held)
    assert refusal(usd, stage, path).startswith(reason)


@pytest.mark.parametrize(
    "types",
    [
        *({part: ""} for part in ("name", "value", "distance", "seconds")),
        *({part: "Float3"} for part in ("name", "distance", "seconds")),
        {"distance": "String"},
    ],
    ids=str,
)
def test_a_reaction_with_a_part_missing_or_of_another_type_is_not_complete(
    usd: UsdApi, stage: Stage, types: dict[str, str]
) -> None:
    path = by_hand(usd, stage.GetPrimAtPath(DOOR), "size", "Double", 1.0, types=types)
    assert refusal(usd, stage, path) == "it is not complete"


@pytest.mark.parametrize("key", ["", "e", "SPACE", "E\n", 5])
def test_a_reaction_to_a_key_that_nobody_can_press_cannot_run(usd: UsdApi, stage: Stage, key: object) -> None:
    author(usd, stage, React(DOOR, None, None, "size", 4, key="E"))
    prim = stage.GetPrimAtPath(f"{DOOR}/React_size")
    if isinstance(key, str):
        prim.GetAttribute("lmchat:key").Set(key)
    else:
        prim.RemoveProperty("lmchat:key")
        prim.CreateAttribute("lmchat:key", usd.Sdf.ValueTypeNames.Int).Set(key)
    said = refusal(usd, stage, f"{DOOR}/React_size")
    assert said == f"it waits for a key that LM Chat does not know: {key!r}"


def test_a_reaction_whose_object_is_gone_says_which(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, React(DOOR, BALL, 1, "size", 4, near="/World"))
    path = f"{DOOR}/React_size"
    near = stage.GetPrimAtPath(path).GetRelationship("lmchat:near")
    near.SetTargets(["/World/Gone"])
    assert refusal(usd, stage, path) == "the object of near is not in the scene"
    near.SetTargets(["/World"])
    stage.RemovePrim(BALL)
    assert refusal(usd, stage, path) == "the object of watch is not in the scene"


def test_a_material_can_react_to_what_comes_near_an_object(usd: UsdApi, stage: Stage) -> None:
    lamp = stage.DefinePrim("/World/Looks/Lamp", "Shader")
    lamp.CreateAttribute("inputs:glow", usd.Sdf.ValueTypeNames.Float).Set(0.0)
    author(usd, stage, React("/World/Looks/Lamp", BALL, 1, "inputs:glow", 5, near=DOOR))
    (reaction,), faults = found(usd, stage)
    assert (reaction.value, faults) == (5, [])


def test_a_reaction_at_the_top_of_the_scene_changes_nothing(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, React(DOOR, BALL, 1, "size", 4))
    layer = stage.GetRootLayer()
    assert usd.Sdf.CopySpec(layer, f"{DOOR}/React_size", layer, "/React_size")
    reactions, faults = found(usd, stage)
    assert [str(one.prim.GetPath()) for one in reactions] == [f"{DOOR}/React_size"]
    assert faults == ["/React_size: attribute not found: /.size"]


# ------------------------------------------------------------------------------------ programs


@pytest.mark.parametrize(
    "code",
    [
        "x = 1",
        "\ufeffx = 1\r\n\tpass\n",
        "'''a'''\n\"\"\"b\"\"\"\n'\\n' \"\\\\\"  # \\",
        "# ñ \N{GRINNING FACE} \u2028 \x07 \x7f <&> @x@ `y` ${z}",
        "\n\n  x = 1  \n\n",
    ],
)
def test_the_code_of_a_program_is_kept_as_it_is_also_in_a_file(
    usd: UsdApi, stage: Stage, code: str, tmp_path: Path
) -> None:
    """The user approved this very text: with any other, the digest is another one."""
    author(usd, stage, SetScript("/World/Program", code))
    for suffix in ("usda", "usdc"):
        file = str(tmp_path / f"scene.{suffix}")
        assert stage.GetRootLayer().Export(file)
        (program,) = usd.logic.programs_in(usd.Usd.Stage.Open(usd.Sdf.Layer.OpenAsAnonymous(file)))
        assert (program.path, program.code) == ("/World/Program", code)


def test_a_program_takes_the_place_of_another_only(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetScript("/World/P", "old"), SetScript("/World/P", PROGRAM))
    assert [program.code for program in usd.logic.programs_in(stage)] == [PROGRAM]
    author(usd, stage, React(DOOR, BALL, 1, "size", 4))
    for path in (DOOR, f"{DOOR}/React_size"):
        with pytest.raises(ValueError, match=f"already exists at {path}, and it is not a program"):
            plan(usd, stage, SetScript(path, PROGRAM))


def test_new_logic_at_a_path_keeps_the_prims_that_are_inside(usd: UsdApi, stage: Stage) -> None:
    """The user approves another program, and not that the ones inside it are deleted."""
    author(usd, stage, SetScript("/World/P", "old"), SetScript("/World/P/Inside", PROGRAM))
    author(usd, stage, React(DOOR, BALL, 1, "size", 4))
    stage.DefinePrim(f"{DOOR}/React_size/Note", "Xform")
    before = layer_texts(stage)
    written = author(usd, stage, SetScript("/World/P", "new"))
    assert [(one.path, one.code) for one in usd.logic.programs_in(stage)] == [
        ("/World/P", "new"),
        ("/World/P/Inside", PROGRAM),
    ]
    written.undo()
    assert layer_texts(stage) == before
    author(usd, stage, React(DOOR, None, None, "size", 8, key="E"))
    assert stage.GetPrimAtPath(f"{DOOR}/React_size/Note")


def test_only_a_scope_is_logic_and_a_file_cannot_have_another_prim_replaced(
    usd: UsdApi, stage: Stage
) -> None:
    prim = stage.DefinePrim("/World/House", "Xform")
    prim.CreateAttribute("lmchat:logic", usd.Sdf.ValueTypeNames.Token).Set("program")
    prim.CreateAttribute("lmchat:code", usd.Sdf.ValueTypeNames.String).Set(PROGRAM)
    assert usd.logic.logic_of(prim) == ""
    with pytest.raises(ValueError, match="already exists at /World/House, and it is not a program"):
        plan(usd, stage, SetScript("/World/House", PROGRAM))


def test_what_is_not_a_program_is_not_taken_for_one(usd: UsdApi, stage: Stage) -> None:
    text, token = usd.Sdf.ValueTypeNames.String, usd.Sdf.ValueTypeNames.Token
    for path, kind, logic, code in (
        ("/A", "Xform", "program", PROGRAM),  # another type
        ("/B", "Scope", "Program", PROGRAM),
        ("/C", "Scope", "program", "  \n"),
        ("/D", "Scope", "program", None),
    ):
        prim = stage.DefinePrim(path, kind)
        prim.CreateAttribute("lmchat:logic", token).Set(logic)
        if code is not None:
            prim.CreateAttribute("lmchat:code", text).Set(code)
    author(usd, stage, SetScript("/E", PROGRAM))
    stage.GetPrimAtPath("/E").SetActive(False)
    assert usd.logic.programs_in(stage) == []


def test_logic_is_said_in_words(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetScript("/World/P", PROGRAM))
    author(usd, stage, React(DOOR, BALL, 2, "size", 4, seconds=0.5))
    author(usd, stage, React(DOOR, BALL, 2, "translate", (0, 1, 0), near="/World"))
    author(usd, stage, Animate(DOOR, "size", (0, 1), (1, 2)))

    def said(path: str) -> tuple[str, ...]:
        return usd.motion.motion_of(stage.GetPrimAtPath(path))

    assert said("/World/P") == ("program: 2 line(s) of Python that LM Chat runs while the scene plays",)
    assert said(f"{DOOR}/React_size") == (
        f"reaction: while {BALL} is within 2 of its first place, size of {DOOR} goes from 1.0 to 4.0 in "
        "0.5 s, and back",
    )
    assert said(f"{DOOR}/React_translate") == (
        f"reaction: while {BALL} is within 2 of /World, translate of {DOOR} goes from (0, 0, 0) to "
        "(0, 1, 0) in 1 s, and back",
    )
    assert said(DOOR) == (
        f"reacts: see {DOOR}/React_size",
        f"reacts: see {DOOR}/React_translate",
        "animated: size, 2 keys from 0 to 1 s",
    )
    assert value(stage, f"{DOOR}.size", 24) == 2
