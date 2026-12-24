# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Static scan of the v2 package: module names and the imports of each file."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_ROOT = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
PACKAGE = "orlandodorival.lm_chat"
PACKAGE_DIR = EXT_ROOT / "orlandodorival" / "lm_chat"
LAYERS = ("domain", "providers", "scene", "tools", "agent", "app", "cli", "mcp_server", "live_server", "kit")


@dataclass(frozen=True)
class ModuleInfo:
    """One v2 module and the absolute names it imports.

    ``imports_on_load`` leaves out what only a function imports, or a type checker.
    """

    name: str
    path: Path
    layer: str
    imports: frozenset[str]
    imports_on_load: frozenset[str]

    def imports_top_level(self, *roots: str) -> bool:
        return any(name.split(".")[0] in roots for name in self.imports)

    def internal_layers(self) -> frozenset[str]:
        prefix = PACKAGE + "."
        return frozenset(
            name[len(prefix) :].split(".")[0] for name in self.imports if name.startswith(prefix)
        )


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(EXT_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _runs_on_load(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and what is in it, except the bodies of functions and of ``if TYPE_CHECKING:``."""
    yield node
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        return
    children: Iterable[ast.AST] = ast.iter_child_nodes(node)
    if isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
        children = node.orelse
    for child in children:
        yield from _runs_on_load(child)


def _imports(nodes: Iterable[ast.AST], path: Path, module_name: str) -> frozenset[str]:
    is_package = path.name == "__init__.py"
    package_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    found: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                anchor = package_parts[: len(package_parts) - (node.level - 1)]
                base = ".".join([*anchor, node.module] if node.module else anchor)
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return frozenset(found)


def scan() -> tuple[ModuleInfo, ...]:
    """Return every module of the v2 layers, sorted by name."""
    modules: list[ModuleInfo] = []
    for layer in LAYERS:
        for path in sorted((PACKAGE_DIR / layer).rglob("*.py")):
            name = _module_name(path)
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
            every, on_load = (_imports(nodes, path, name) for nodes in (ast.walk(tree), _runs_on_load(tree)))
            modules.append(ModuleInfo(name, path, layer, every, on_load))
    return tuple(modules)
