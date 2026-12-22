# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Domain values to pxr values and back."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain.errors import PrimNotFoundError
from orlandodorival.lm_chat.domain.scene import AttrValue

from .conftest import UsdApi


def _world_with_attributes(usd: UsdApi) -> object:
    stage = usd.new_world()
    prim = stage.GetPrimAtPath("/World/Cube")
    types = usd.Sdf.ValueTypeNames
    for name, type_name in {
        "lm:flag": types.Bool,
        "lm:count": types.Int,
        "lm:small": types.UChar,
        "lm:ratio": types.Float,
        "lm:label": types.String,
        "lm:texture": types.Asset,
        "lm:offset": types.Float3,
        "lm:xform": types.Matrix4d,
        "lm:points": types.Point3fArray,
        "lm:weights": types.DoubleArray,
        "lm:indices": types.IntArray,
        "lm:mask": types.BoolArray,
    }.items():
        prim.CreateAttribute(name, type_name)
    return stage


def test_to_vec3d_and_back(usd: UsdApi) -> None:
    vector = usd.values.to_vec3d((1, 2.5, -3))
    assert isinstance(vector, usd.Gf.Vec3d)
    assert usd.values.from_vec3(vector) == (1.0, 2.5, -3.0)
    assert usd.values.from_vec3(usd.Gf.Vec3f(0.5, 0.0, 1.0)) == (0.5, 0.0, 1.0)


@pytest.mark.parametrize("value", ["abc", 3.0, (1.0, 2.0)])
def test_from_vec3_rejects_non_vectors(usd: UsdApi, value: object) -> None:
    assert usd.values.from_vec3(value) is None


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("lm:flag", True, True),
        ("lm:count", -4, -4),
        ("lm:small", 255, 255),
        ("lm:ratio", 2, 2.0),
        ("lm:label", "hello", "hello"),
        ("size", 3, 3.0),
        ("purpose", "render", "render"),
    ],
)
def test_coerce_scalars(usd: UsdApi, name: str, value: AttrValue, expected: object) -> None:
    stage = _world_with_attributes(usd)
    converted = usd.values.coerce_attribute_value(stage, "/World/Cube", name, value)
    assert converted == expected
    assert type(converted) is type(expected)


def test_coerce_asset(usd: UsdApi) -> None:
    stage = _world_with_attributes(usd)
    converted = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:texture", "./tex.png")
    assert converted == usd.Sdf.AssetPath("./tex.png")


def test_coerce_gf_values(usd: UsdApi) -> None:
    stage = _world_with_attributes(usd)
    offset = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:offset", (1, 2, 3))
    assert offset == usd.Gf.Vec3f(1.0, 2.0, 3.0)
    identity = tuple(float(value) for value in range(16))
    matrix = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:xform", identity)
    assert isinstance(matrix, usd.Gf.Matrix4d)
    assert matrix[3][3] == 15.0


def test_coerce_arrays(usd: UsdApi) -> None:
    stage = _world_with_attributes(usd)
    points = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:points", (0, 0, 0, 1, 1, 1))
    assert isinstance(points, usd.Vt.Vec3fArray)
    assert [tuple(point) for point in points] == [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
    weights = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:weights", (0.25, 0.75))
    assert list(weights) == [0.25, 0.75]


def test_integer_and_bool_arrays_take_the_floats_the_tools_send(usd: UsdApi) -> None:
    """``AttrValue`` arrays are float tuples, so int[] and bool[] must accept integral floats."""
    stage = _world_with_attributes(usd)
    indices = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:indices", (0.0, 1.0, 2.0))
    assert isinstance(indices, usd.Vt.IntArray)
    assert list(indices) == [0, 1, 2]
    mask = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:mask", (1.0, 0.0))
    assert list(mask) == [True, False]
    count = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:count", 2.0)
    assert count == 2
    assert type(count) is int


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("lm:flag", 1),
        ("lm:count", True),
        ("lm:count", 1.5),
        ("lm:small", 256),
        ("lm:small", -1),
        ("lm:ratio", "fast"),
        ("lm:label", 3),
        ("lm:offset", (1.0, 2.0)),
        ("lm:offset", "up"),
        ("lm:points", (1.0, 2.0, 3.0, 4.0)),
        ("lm:indices", (0.0, 1.5)),
        ("lm:mask", (0.0, 2.0)),
        ("purpose", "everything"),
        ("lm:missing", 1),
    ],
)
def test_coerce_rejects_bad_values(usd: UsdApi, name: str, value: AttrValue) -> None:
    stage = _world_with_attributes(usd)
    with pytest.raises(ValueError, match=r"\S"):
        usd.values.coerce_attribute_value(stage, "/World/Cube", name, value)


@pytest.mark.parametrize(
    ("type_name", "largest", "too_large"),
    [
        ("half", 65504.0, 1e10),
        ("half3", (65504.0, 2.0, 3.0), (1e10, 2.0, 3.0)),
        ("color3h", (1.0, 2.0, -65504.0), (1.0, 2.0, -1e10)),
        ("quath", (1.0, 0.0, 0.0, 65504.0), (1.0, 0.0, 0.0, 65520.0)),
        ("half[]", (1.0, 65504.0), (1.0, 1e10)),
        ("half3[]", (1.0, 2.0, 3.0, 4.0, 5.0, 65504.0), (1.0, 2.0, 3.0, 4.0, 5.0, 1e10)),
        ("float", 3.4e38, 1e39),
        ("float3", (3.4e38, 2.0, 3.0), (1e39, 2.0, 3.0)),
        ("point3f[]", (1.0, 2.0, 3.4e38), (1.0, 2.0, 1e39)),
        ("quatf", (1.0, 0.0, 0.0, 3.4e38), (1.0, 0.0, 0.0, 1e39)),
        ("PointFloat", (1.0, 2.0, 3.4e38), (1.0, 2.0, 1e39)),
        ("NormalFloat", (1.0, 2.0, 3.4e38), (1.0, 2.0, 1e39)),
        ("ColorFloat", (1.0, 2.0, 3.4e38), (1.0, 2.0, 1e39)),
        ("VectorFloat", (1.0, 2.0, 3.4e38), (1.0, 2.0, 1e39)),
    ],
)
def test_a_value_too_large_for_the_type_is_refused(
    usd: UsdApi, type_name: str, largest: AttrValue, too_large: AttrValue
) -> None:
    stage = usd.new_world()
    attribute = stage.GetPrimAtPath("/World/Cube").CreateAttribute(
        "lm:narrow", usd.Sdf.ValueTypeNames.Find(type_name)
    )
    assert attribute.Set(usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:narrow", largest))
    assert "inf" not in str(attribute.Get())
    with pytest.raises(ValueError, match=r"does not fit in \w+: the largest (half|float) is \d"):
        usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:narrow", too_large)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_a_number_that_is_not_finite_is_not_a_range_error(usd: UsdApi, value: float) -> None:
    stage = _world_with_attributes(usd)
    converted = usd.values.coerce_attribute_value(stage, "/World/Cube", "lm:ratio", value)
    assert repr(converted) == repr(value)


def test_a_double_takes_values_beyond_a_float(usd: UsdApi) -> None:
    stage = usd.new_world()
    assert usd.values.coerce_attribute_value(stage, "/World/Cube", "size", 1e300) == 1e300


def test_coerce_on_missing_prim(usd: UsdApi) -> None:
    with pytest.raises(PrimNotFoundError):
        usd.values.coerce_attribute_value(usd.new_world(), "/World/Nope", "size", 1.0)
