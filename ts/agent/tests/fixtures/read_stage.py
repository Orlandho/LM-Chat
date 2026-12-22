# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Print the composed prims of a USD file as JSON, read with usd-core alone.

Usage: ``python read_stage.py FILE``. It shares no code with LM-Chat, so the tests can
check what the MCP server wrote without trusting the server. Values are printed with
``repr``, so any difference in type or value shows.

It covers the stage metadata and, for each composed prim, its type and its authored metadata
and properties. It does not cover what USD does not compose or does not report: a payload or
reference to a missing file, an inherit from a missing class, and variants not selected.
"""

import json
import sys

from pxr import Usd, UsdGeom


def show(value):
    # List operations (API schemas, references) have no useful repr, but str() lists them.
    return str(value) if " object at 0x" in repr(value) else repr(value)


def metadata(owner):
    return {name: show(value) for name, value in sorted(owner.GetAllAuthoredMetadata().items())}


def describe_property(prop):
    found = {"metadata": metadata(prop)}
    if isinstance(prop, Usd.Relationship):
        found["targets"] = [str(path) for path in prop.GetTargets()]
    else:
        found["value"] = repr(prop.Get())
        found["samples"] = {str(time): repr(prop.Get(time)) for time in prop.GetTimeSamples()}
        found["connections"] = [str(path) for path in prop.GetConnections()]
    return found


stage = Usd.Stage.Open(sys.argv[1])
default_prim = stage.GetDefaultPrim()
result = {
    "stage": {
        "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
        "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
        "defaultPrim": str(default_prim.GetPath()) if default_prim else None,
        "metadata": metadata(stage.GetPseudoRoot()),
        "sublayers": list(stage.GetRootLayer().subLayerPaths),
    },
    # TraverseAll also lists inactive, undefined and abstract prims.
    "prims": {
        str(prim.GetPath()): {
            "type": str(prim.GetTypeName()),
            "metadata": metadata(prim),
            "properties": {prop.GetName(): describe_property(prop) for prop in prim.GetAuthoredProperties()},
        }
        for prim in stage.TraverseAll()
    },
}
json.dump(result, sys.stdout)
