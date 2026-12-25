# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Static import rules of ADR-006, checked on the source of every v2 module."""

from __future__ import annotations

import ast
import sys
from dataclasses import replace

import pytest

from .package_scan import LAYERS, PACKAGE, ModuleInfo, scan

MODULES = scan()
IDS = [m.name for m in MODULES]
APP_MODULES = frozenset(m.name for m in MODULES if m.layer == "app")

# Internal layers each layer may import (besides itself).
ALLOWED_LAYERS: dict[str, frozenset[str]] = {
    "domain": frozenset(),
    "providers": frozenset({"domain"}),
    "scene": frozenset({"domain"}),
    "tools": frozenset({"domain", "scene"}),
    "agent": frozenset({"domain", "providers", "scene", "tools"}),
    "app": frozenset({"domain", "providers", "scene", "tools", "agent", "live_server"}),
    "cli": frozenset({"domain", "providers", "scene", "tools", "agent", "app"}),
    "mcp_server": frozenset({"domain", "scene", "tools", "agent"}),
    "live_server": frozenset({"domain", "scene", "tools", "agent"}),
    "kit": frozenset(LAYERS) - {"cli", "mcp_server"},
}
# One module of a layer that is not allowed. The reason of each is in ADR-006.
ALLOWED_MODULES: dict[str, str] = {f"{PACKAGE}.mcp_server.main": f"{PACKAGE}.app.settings_file"}


def test_every_layer_has_modules() -> None:
    assert {m.layer for m in MODULES} == set(LAYERS)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_only_kit_imports_omni_or_carb(module: ModuleInfo) -> None:
    if module.layer != "kit":
        assert not module.imports_top_level("omni", "carb"), sorted(module.imports)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_only_scene_imports_pxr(module: ModuleInfo) -> None:
    if module.layer != "scene":
        assert not module.imports_top_level("pxr"), sorted(module.imports)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_only_mcp_server_imports_the_mcp_sdk(module: ModuleInfo) -> None:
    # The SDK is an optional extra: Kit does not have it, and tools/mcp.py is our own client.
    if module.layer != "mcp_server":
        assert not module.imports_top_level("mcp", "mcp_types"), sorted(module.imports)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_layer_dependencies(module: ModuleInfo) -> None:
    allowed = ALLOWED_LAYERS[module.layer] | {module.layer}
    if single := ALLOWED_MODULES.get(module.name):
        others = {name for name in module.imports if name != single and not name.startswith(f"{single}.")}
        assert others != module.imports, f"{single} is not used any more"
        module = replace(module, imports=frozenset(others))
    assert module.internal_layers() <= allowed, sorted(module.internal_layers() - allowed)


@pytest.mark.parametrize("module", [m for m in MODULES if m.layer == "domain"], ids=lambda m: m.name)
def test_domain_uses_only_the_standard_library(module: ModuleInfo) -> None:
    external = {
        name
        for name in module.imports
        if not name.startswith(PACKAGE) and name.split(".")[0] not in sys.stdlib_module_names
    }
    assert not external, sorted(external)


def test_package_inits_of_kit_and_scene_stay_light() -> None:
    by_name = {m.name: m for m in MODULES}
    assert not by_name[f"{PACKAGE}.kit"].imports
    assert not by_name[f"{PACKAGE}.app"].imports
    assert not by_name[f"{PACKAGE}.cli"].imports
    assert not by_name[f"{PACKAGE}.mcp_server"].imports
    assert not by_name[f"{PACKAGE}.live_server"].imports
    scene_init = by_name[f"{PACKAGE}.scene"]
    for name in scene_init.imports:
        target = by_name.get(name)
        assert target is None or not target.imports_top_level("pxr"), name


def _loaded_with(name: str) -> frozenset[str]:
    """Every name that importing the module ``name`` imports, following the modules of the package."""
    by_name = {m.name: m for m in MODULES}
    names: set[str] = set()
    todo = [name]
    while todo:
        parts = todo.pop().split(".")
        # Importing a module runs the ``__init__`` of its packages too.
        for size in range(1, len(parts) + 1):
            module = ".".join(parts[:size])
            if module not in names:
                names.add(module)
                if module in by_name:
                    todo.extend(by_name[module].imports_on_load)
    return frozenset(names)


def test_the_server_for_a_file_has_no_code_for_the_keys_or_to_change_the_settings() -> None:
    """It reads one group of the settings file (LMCHAT-125). The handlers of the messages do not."""
    names = {m.name: _loaded_with(m.name) for m in MODULES if m.layer == "mcp_server"}
    of_app = {name: {n for n in loaded if n in APP_MODULES} for name, loaded in names.items()}
    read_only = {f"{PACKAGE}.app", f"{PACKAGE}.app._files", f"{PACKAGE}.app.settings_file"}
    main = f"{PACKAGE}.mcp_server.main"
    assert {name: found for name, found in of_app.items() if found} == {
        main: read_only,
        f"{PACKAGE}.mcp_server.__main__": read_only,
    }
    # The rule can fail: this is what all of the settings would bring.
    assert f"{PACKAGE}.app._settings_merge" in _loaded_with(f"{PACKAGE}.app.settings")


def test_loading_the_extension_does_not_import_omni_ui() -> None:
    """An app without an interface does not have it: only the modules that draw may need it (LMCHAT-104)."""
    assert "omni.ui" not in _loaded_with(f"{PACKAGE}.kit.extension")
    # The rule can fail: it sees through the package, and these modules are what the window needs.
    assert "omni.usd" in _loaded_with(f"{PACKAGE}.kit.extension")
    drawing = {
        f"{PACKAGE}.kit.{name}" for name in ("approval", "live", "menu", "problems", "settings", "window")
    }
    assert all("omni.ui" in _loaded_with(name) for name in drawing)
    outside_tests = {m.name for m in MODULES if "omni.ui" in m.imports and ".kit.tests" not in m.name}
    assert outside_tests == drawing


def test_the_chat_logic_stays_out_of_the_window() -> None:
    """CI does not run ``kit/``, so what is there again would lose its tests (``app/test_chat.py``)."""
    names = {"ChatController", "ChatView"}
    defined = [
        (module.name, node.name)
        for module in MODULES
        for node in ast.walk(ast.parse(module.path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    assert sorted(defined) == [(f"{PACKAGE}.app.chat", name) for name in sorted(names)]
