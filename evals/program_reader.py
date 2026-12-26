# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Reads a program that a model wrote for a scene, in place of the user who would approve it.

An evaluation approves by itself, and a program runs with every right of this process. So the scripted user
approves only what uses the names that ``add_scene_script`` offers for the logic of a scene: ``scene``,
``math`` and harmless built-in functions. No other import, no file, no ``stage`` (it can write files), and no
attribute that leads out of there. Nor ``str.format``, which reads attributes that its text names: what it
prints goes to the model, and the keys of the providers are in the environment. Everything that is not on the
list is refused, so a program that is fine can be refused too, and the scenario then fails with the reason.

It is a careful reader, not a sandbox: do not evaluate a model that you do not trust on a computer with
secrets. Nothing stops a program that never ends, except Ctrl-C.
"""

from __future__ import annotations

import ast
import builtins
import math
import types

_BUILTINS = frozenset(
    {
        *("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "hasattr", "int"),
        *("isinstance", "iter", "len", "list", "map", "max", "min", "next", "pow", "print", "range", "repr"),
        *("reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip"),
        *("Exception", "IndexError", "KeyError", "TypeError", "ValueError", "ZeroDivisionError"),
        "__name__",
    }
)
_SCENE = frozenset({"position", "distance", "get", "set", "pressed", "clicked", "state"})
_MATH = frozenset(dir(math))
_KNOWN = (
    frozenset(name for kind in (dict, float, int, list, set, str, tuple) for name in dir(kind))
    | _MATH
    | _SCENE
)
# The attributes that lead from a harmless value to the frame that runs, and from there to everything. A
# format does it with the attributes that its text names.
_INNER = (
    frozenset(
        name
        for kind in (
            types.AsyncGeneratorType,
            types.BuiltinFunctionType,
            types.CodeType,
            types.CoroutineType,
            types.FrameType,
            types.FunctionType,
            types.GeneratorType,
            types.MethodType,
            types.ModuleType,
            types.TracebackType,
        )
        for name in dir(kind)
    )
    - _KNOWN
) | {"format", "format_map"}
_NEVER_NAMED = frozenset({"stage", "__builtins__", "__loader__", "__spec__"})
_NEVER = (ast.AsyncFor, ast.AsyncFunctionDef, ast.AsyncWith, ast.Await, ast.MatchClass)


def why_refused(code: str) -> str | None:
    """Why the scripted user does not approve ``code``, or None. Code that Python cannot read is harmless."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None  # the tool tells the model what is wrong with it
    except (MemoryError, RecursionError):
        return "the scripted user refused a program, because it is too deep to read"
    nodes = list(ast.walk(tree))
    own = {node.attr for node in nodes if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)}
    own |= {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    asked = {id(name) for node in nodes for name in _only_asked(node)}
    for node in nodes:
        reason = None if id(node) in asked else _why_not(node, own)
        if reason is not None:
            return (
                f"the scripted user refused a program, because of line {getattr(node, 'lineno', 1)}: {reason}"
            )
    return None


def _why_not(node: ast.AST, own: set[str]) -> str | None:
    """What is wrong with one node. ``own`` are the attributes and functions of the program itself."""
    match node:
        case ast.Import(names=names) if any(alias.name != "math" for alias in names):
            what = f"imports {', '.join(alias.name for alias in names)}"
        case ast.ImportFrom(module=module) if module != "math":
            what = f"imports from {module or 'a package'}"
        case ast.Name(id=name) if name in _NEVER_NAMED or _is_a_risky_builtin(node):
            what = f"uses {name}"
        case ast.Attribute(attr=name) if name.startswith("_") or name not in _KNOWN | own or name in _INNER:
            what = f"uses .{name}, which is not a part of scene, math or a plain value"
        case ast.Attribute(attr=name, ctx=ast.Store() | ast.Del()) if name in _MATH:
            what = f"changes .{name}: LM Chat and the checks use math too"
        case _ if isinstance(node, _NEVER):
            what = f"uses {type(node).__name__}"
        case _:
            return None
    return f"it {what}"


def _is_a_risky_builtin(name: ast.Name) -> bool:
    """Whether the program gets a built-in that is not on the list. To give that name to a value is fine."""
    return isinstance(name.ctx, ast.Load) and hasattr(builtins, name.id) and name.id not in _BUILTINS


def _only_asked(node: ast.AST) -> list[ast.Name]:
    """The names of which ``node`` only asks whether they are true: ``open`` is a good name for a door."""
    match node:
        case ast.If(test=test) | ast.IfExp(test=test) | ast.While(test=test):
            pending: list[ast.expr] = [test]
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            pending = [operand]
        case _:
            return []
    names: list[ast.Name] = []
    for part in pending:  # it grows meanwhile
        if isinstance(part, ast.BoolOp):
            pending += part.values
        elif isinstance(part, ast.Name):
            names.append(part)
    return names
