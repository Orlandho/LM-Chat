# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``FunctionCatalog`` over the official lists of the Kit app that is open (LMCHAT-149).

=============  ======================================================================
``ACTION``     ``omni.kit.actions.core.get_action_registry().get_all_actions()``
``COMMAND``    ``omni.kit.commands.get_commands_list()``
``SETTING``    ``carb.settings.get_settings().get_settings_dictionary("/")``
``EXTENSION``  ``omni.kit.app.get_app().get_extension_manager().get_extensions()``
=============  ======================================================================

An app can lack the extension of the actions: then that list is empty. Nothing is kept from one search to the
next but what the extensions say about themselves, because the user can enable another one at any time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from importlib import import_module
from typing import Any, cast

import carb.settings
import omni.kit.app
import omni.kit.commands

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind
from ..tools.app_ports import FunctionCatalog
from ._app_lists import (
    as_json,
    command_name,
    command_parameters,
    first_paragraph,
    parameter_texts,
    setting_paths,
)

_LOG = logging.getLogger(__name__)


def action_registry() -> Any:  # noqa: ANN401 - omni has no stubs
    """The registry of actions, or None if this app has none."""
    try:
        return import_module("omni.kit.actions.core").get_action_registry()
    except (ImportError, AttributeError):
        return None


def _extension_manager() -> Any:  # noqa: ANN401 - omni has no stubs
    return omni.kit.app.get_app().get_extension_manager()


class KitFunctionCatalog(FunctionCatalog):
    """The lists of this Kit process (see the module docstring)."""

    def __init__(self) -> None:
        self._about: dict[str, tuple[str, str]] = {}  # title and description, by the id of the extension

    def functions(self, kind: FunctionKind) -> Iterable[AppFunction]:
        """See ``FunctionCatalog.functions``."""
        lists: Mapping[FunctionKind, Callable[[], Iterator[AppFunction]]] = {
            FunctionKind.ACTION: self._actions,
            FunctionKind.COMMAND: self._commands,
            FunctionKind.SETTING: self._settings,
            FunctionKind.EXTENSION: self._extensions,
        }
        return lists[kind]()

    def details(self, function: AppFunction) -> FunctionDetails:
        """See ``FunctionCatalog.details``."""
        try:
            return self._details(function)
        except Exception:  # it runs code of any extension, such as the __repr__ of a default value
            _LOG.warning("LM Chat could not find out more about %s", function.name, exc_info=True)
            return FunctionDetails()

    def _details(self, function: AppFunction) -> FunctionDetails:
        match function.kind:
            case FunctionKind.ACTION:
                extension, _, name = function.name.partition("/")
                action = action_registry().get_action(extension, name)
                return FunctionDetails(parameter_texts(dict(action.parameters or {})) if action else ())
            case FunctionKind.COMMAND:
                command = cast("type | None", omni.kit.commands.get_command_class(function.name))
                if command is None:
                    return FunctionDetails()
                undoable = callable(cast("object", getattr(command, "undo", None)))
                return FunctionDetails(command_parameters(command), undoable)
            case FunctionKind.SETTING:
                value = cast("object", carb.settings.get_settings().get(function.name))
                return FunctionDetails.with_value(as_json(value), undoable=True)  # with ChangeSetting
            case FunctionKind.EXTENSION:
                return FunctionDetails.with_value(
                    bool(_extension_manager().is_extension_enabled(function.name)), undoable=False
                )

    def _actions(self) -> Iterator[AppFunction]:
        registry = action_registry()
        for action in () if registry is None else registry.get_all_actions():
            yield AppFunction(
                FunctionKind.ACTION,
                f"{action.extension_id}/{action.id}",
                str(action.display_name or ""),
                str(action.description or ""),
            )

    def _commands(self) -> Iterator[AppFunction]:
        names: set[str] = set()
        for command in cast("Sequence[type]", omni.kit.commands.get_commands_list()):
            name = command_name(command)
            if name not in names:  # two extensions can have one of the same name: Omniverse runs only one
                names.add(name)
                yield AppFunction(FunctionKind.COMMAND, name, description=first_paragraph(command.__doc__))

    def _settings(self) -> Iterator[AppFunction]:
        tree = cast(
            "Mapping[str, object] | None",
            carb.settings.get_settings().get_settings_dictionary("/").get_dict(),
        )
        return (AppFunction(FunctionKind.SETTING, path) for path in setting_paths(tree or {}))

    def _extensions(self) -> Iterator[AppFunction]:
        manager = _extension_manager()
        names: set[str] = set()
        installed = cast("Sequence[Mapping[str, object]]", manager.get_extensions())
        # Of an extension with several versions, the one that is on is the one that counts.
        for extension in sorted(installed, key=lambda extension: not extension.get("enabled")):
            name = str(extension["name"])
            if name not in names:
                names.add(name)
                yield AppFunction(
                    FunctionKind.EXTENSION, name, *self._what_it_is(manager, str(extension["id"]))
                )

    def _what_it_is(self, manager: Any, extension_id: str) -> tuple[str, str]:  # noqa: ANN401 - no stubs
        if extension_id not in self._about:
            info = manager.get_extension_dict(extension_id)
            package = cast("Mapping[str, object]", (info.get_dict() if info else {}).get("package") or {})
            title, description = package.get("title"), package.get("description")
            self._about[extension_id] = str(title or ""), first_paragraph(str(description or ""))
        return self._about[extension_id]
