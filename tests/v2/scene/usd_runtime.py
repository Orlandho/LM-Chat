# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Real usd-core for tests, while ``tests/conftest.py`` still mocks every ``pxr`` import.

The v1 test suite installs a ``sys.meta_path`` finder that turns ``pxr`` imports into
mocks, and puts mock ``pxr`` modules in ``sys.modules``. ``load()`` imports the real
``pxr`` and the pxr-based scene modules once, with that finder set aside, and then
puts the mocks back. ``activated()`` swaps the real modules in for one test only, so
v1 tests that run later still see their mocks. Both go away when the v1 mocks are
deleted (work piece (e)).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed.importlib import MetaPathFinderProtocol

_PACKAGE = "orlandodorival.lm_chat.scene"
_SCENE_MODULES = (
    f"{_PACKAGE}.usd_values",
    f"{_PACKAGE}.usd_network",
    f"{_PACKAGE}.usd_read",
    f"{_PACKAGE}.usd_before",
    f"{_PACKAGE}.usd_reparent",
    f"{_PACKAGE}.usd_gateway",
    f"{_PACKAGE}.usd_author",
    f"{_PACKAGE}.usd_animation",
    f"{_PACKAGE}.usd_physics",
    f"{_PACKAGE}.usd_logic",
    f"{_PACKAGE}.usd_motion",
    f"{_PACKAGE}.scene_player",
    f"{_PACKAGE}.stage_play",
)
_PXR_MODULES = (
    "pxr.Ar",
    "pxr.Gf",
    "pxr.Kind",
    "pxr.Sdf",
    "pxr.Tf",
    "pxr.Usd",
    "pxr.UsdGeom",
    "pxr.UsdLux",
    "pxr.UsdPhysics",
    "pxr.UsdShade",
    "pxr.Vt",
)


@dataclass(frozen=True)
class UsdRuntime:
    """Real pxr modules and the scene modules imported against them."""

    modules: dict[str, ModuleType]

    def module(self, name: str) -> ModuleType:
        """Return one loaded module by its full name."""
        return self.modules[name]


_cache: list[UsdRuntime | None] = []


def load() -> UsdRuntime | None:
    """Import real usd-core and the scene modules once. None when usd-core is missing."""
    if not _cache:
        _cache.append(_load())
    return _cache[0]


@contextmanager
def activated(runtime: UsdRuntime) -> Generator[None]:
    """Make the real modules the ones ``import`` returns, for the duration of the block."""
    saved = {name: sys.modules[name] for name in _owned(sys.modules)}
    finders = _remove_mock_finders()
    for name in saved:
        del sys.modules[name]
    sys.modules.update(runtime.modules)
    try:
        yield
    finally:
        for name in _owned(sys.modules):
            del sys.modules[name]
        sys.modules.update(saved)
        sys.meta_path[0:0] = finders


def _load() -> UsdRuntime | None:
    importlib.import_module(_PACKAGE)  # the package itself needs no pxr
    saved = {name: sys.modules[name] for name in _owned(sys.modules)}
    finders = _remove_mock_finders()
    for name in saved:
        del sys.modules[name]
    try:
        if importlib.util.find_spec("pxr") is None:
            return None
        for name in (*_PXR_MODULES, *_SCENE_MODULES):
            importlib.import_module(name)
        return UsdRuntime({name: sys.modules[name] for name in _owned(sys.modules)})
    finally:
        for name in _owned(sys.modules):
            del sys.modules[name]
        sys.modules.update(saved)
        sys.meta_path[0:0] = finders


def _owned(modules: dict[str, ModuleType]) -> list[str]:
    return [name for name in modules if name == "pxr" or name.startswith("pxr.") or name in _SCENE_MODULES]


def _remove_mock_finders() -> list[MetaPathFinderProtocol]:
    finders = [finder for finder in sys.meta_path if type(finder).__name__ == "OmniFinder"]
    for finder in finders:
        sys.meta_path.remove(finder)
    return finders
