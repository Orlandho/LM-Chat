# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The tools for all that is in Omniverse besides the prims of the scene.

That is what the user does with menus, buttons, the preferences and the mouse. Only a host inside Omniverse
has them, and gives them to ``app.compose.build_services`` as ``extra_tools``.
"""

from __future__ import annotations

from collections.abc import Collection

from .app_ports import FunctionCatalog, FunctionRunner, SceneView, StageFiles
from .base import Tool
from .omniverse_tools import FIND_FUNCTIONS, SET_VIEW, FindFunctionsTool, SetViewTool
from .run_function import RUN_FUNCTION, RunFunctionTool
from .scene_file import SCENE_FILE, SceneFileTool


def make_app_tools(
    catalog: FunctionCatalog, runner: FunctionRunner, view: SceneView, files: StageFiles, *, asks: bool = True
) -> tuple[Tool, ...]:
    """The tools about the app.

    ``asks`` False: nobody can approve a call, so the ones that always need it are left out.
    """
    looks: tuple[Tool, ...] = (FindFunctionsTool(catalog), SetViewTool(view))
    return (*looks, RunFunctionTool(catalog, runner, view), SceneFileTool(files)) if asks else looks


def app_prompt(names: Collection[str]) -> str:
    """What the model has to know to choose among the tools ``names``. Empty if none of them is here."""
    parts: list[str] = []
    if SET_VIEW in names:
        parts.append(f"{SET_VIEW} selects prims and moves the view.")
    if SCENE_FILE in names:
        parts.append(f"{SCENE_FILE} opens and saves.")
    if RUN_FUNCTION in names:
        parts.append(
            "For the rest of Omniverse (menus, buttons, the renderer, preferences, extensions), look for the "
            f"exact name with {FIND_FUNCTIONS}, then use {RUN_FUNCTION}."
        )
    elif FIND_FUNCTIONS in names:
        parts.append(f"{FIND_FUNCTIONS} tells what the rest of Omniverse can do.")
    return " ".join(parts)
