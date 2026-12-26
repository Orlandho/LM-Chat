# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The physics engine of Omniverse for ``_playback.Playback``. No omni imports: ``playback.py`` gives them.

The engine is the extension ``omni.physx``. An app can have it on disk and not turned on. Since Kit 107,
another extension runs it with the timeline (``DRIVERS``). There are two, and only one of them may be on:

- ``omni.physics.stageupdate``, with the engine as its ``omni.physics.physx``. Every app that has
  ``omni.physx.bundle`` runs it so;
- ``omni.physx.stageupdate``, which needs nothing but the engine.

``turn_on`` turns on what is on disk, for as long as Kit runs. Kit downloads from its registry what that
depends on and is not on disk, so ``_playback`` tells the user before.

A body that the simulation moves is asked from the engine, because it may not write each step to USD: with
``omni.physx.fabric`` it does not. The engine writes an error to the log when it is asked about a prim that it
does not have. So it is asked only about bodies, only while it runs, and not again about one that it does not
know.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast

from ._playback import ENGINE_NAME, Engine, Simulation

if TYPE_CHECKING:  # it imports pxr
    from ..scene.scene_player import PoseOf

_LOG = logging.getLogger(__name__)
DRIVERS = (("omni.physics.stageupdate", "omni.physics.physx"), ("omni.physx.stageupdate",))
"""What runs the engine with the timeline: one of these, whole. ``turn_on`` prefers the last one."""
_BODY = "PhysicsRigidBodyAPI"


class ExtensionManager(Protocol):
    """The part of Kit's extension manager that is used here."""

    def is_extension_enabled(self, name: str, /) -> bool:
        """Whether an extension, named without its version, is on."""
        ...

    def get_extensions(self) -> Sequence[Mapping[str, object]]:
        """What is on this computer, on or off."""
        ...

    def set_extension_enabled_immediate(self, name: str, enabled: bool, /) -> object:
        """Turn one on, with what it needs."""
        ...


class PhysxInterface(Protocol):
    """The part of ``omni.physx.get_physx_interface()`` that is used here."""

    def is_running(self) -> bool:
        """Whether Play was pressed, or the simulation is attached by code. That is all NVIDIA says of it."""
        ...

    def get_rigidbody_transformation(self, path: str, /) -> Mapping[str, Any]:
        """``ret_val``, and in the world ``position`` (x, y, z) and ``rotation`` (x, y, z, w)."""
        ...


class PhysxSimulation(Simulation):
    """``omni.physx``, if this Omniverse has it. ``interface`` gets it, and is called only while it is on."""

    def __init__(self, manager: ExtensionManager, interface: Callable[[], PhysxInterface]) -> None:
        self._manager = manager
        self._get_interface = interface
        self._strangers: set[str] = set()  # the bodies of this run that the engine does not have
        self._cannot_ask = False

    def engine(self) -> Engine:
        """See ``Simulation.engine``."""
        if self._is_on(ENGINE_NAME) and self._has_driver():
            return Engine.ON
        return Engine.OFF if self._is_on(ENGINE_NAME) or self._is_on_disk(ENGINE_NAME) else Engine.MISSING

    def _has_driver(self) -> bool:
        """Whether something runs the engine with the timeline. Before Kit 107 it did that itself."""
        if any(all(map(self._is_on, driver)) for driver in DRIVERS):
            return True
        return not any(self._is_on_disk(driver[0]) for driver in DRIVERS)

    def turn_on(self) -> bool:
        """See ``Simulation.turn_on``."""
        # The one that is on already, if any: two of them would run each step twice.
        driver = next((driver for driver in DRIVERS if self._is_on(driver[0])), DRIVERS[-1])
        for name in (ENGINE_NAME, *driver):
            if self._is_on(name) or not self._is_on_disk(name):
                continue
            try:
                self._manager.set_extension_enabled_immediate(name, True)
            except Exception:
                _LOG.warning("LM Chat could not turn on %s", name, exc_info=True)
        return self.engine() is Engine.ON

    def is_running(self) -> bool:
        """See ``Simulation.is_running``."""
        interface = self._interface()
        return interface is not None and bool(interface.is_running())

    @property
    def pose_of(self) -> PoseOf:
        """See ``Simulation.pose_of``."""
        return self._pose_of

    def _pose_of(self, prim: object) -> object:
        if _BODY not in cast("Any", prim).GetAppliedSchemas():
            return None
        interface = self._interface()
        if interface is None or not interface.is_running():
            self._strangers.clear()  # the next run can have them
            return None
        path = str(cast("Any", prim).GetPath())
        if path in self._strangers:
            return None
        found = interface.get_rigidbody_transformation(path)
        if not found or not found.get("ret_val"):
            self._strangers.add(path)
            return None
        x, y, z = (float(found["position"][index]) for index in range(3))
        a, b, c, w = (float(found["rotation"][index]) for index in range(4))
        if not (a or b or c or w):  # that is no rotation, so the engine has something else at that path
            return None
        from ..scene.scene_player import rigid_pose  # noqa: PLC0415 - see the top

        return rigid_pose((x, y, z), (a, b, c, w))

    def _interface(self) -> PhysxInterface | None:
        """The engine, or None. It is not kept, because the user can turn it off."""
        if self._cannot_ask or not self._is_on(ENGINE_NAME):
            return None
        try:
            return self._get_interface()
        except Exception:
            self._cannot_ask = True  # else the log would have this for each frame
            _LOG.warning("LM Chat cannot ask %s where its bodies are", ENGINE_NAME, exc_info=True)
            return None

    def _is_on(self, name: str) -> bool:
        return bool(self._manager.is_extension_enabled(name))

    def _is_on_disk(self, name: str) -> bool:
        return any(str(found.get("name")) == name for found in self._manager.get_extensions())
