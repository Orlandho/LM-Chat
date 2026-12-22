# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Print the prims of a USD file as JSON, read with usd-core alone.

Usage: ``python read_stage.py FILE``. It shares no code with LM-Chat, so the tests can
check what the MCP server wrote without trusting the server.
"""

import json
import sys

from pxr import Usd, UsdGeom, UsdShade

stage = Usd.Stage.Open(sys.argv[1])
prims = {}
for prim in stage.Traverse():
    material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
    xformable = UsdGeom.Xformable(prim)
    translate = xformable.GetLocalTransformation().ExtractTranslation() if xformable else None
    prims[str(prim.GetPath())] = {
        "type": str(prim.GetTypeName()),
        "translate": None if translate is None else list(translate),
        "material": str(material),
    }
json.dump(prims, sys.stdout)
